"""Synthetic controller contracts only; never rerun the historical frontend suite."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import ci_node


def fixture_files():
    files = {path: b"# reviewed controller\n" for path in ci_node.CONTROLLERS}
    nodes, hashes = [], {}
    for path, count in zip(ci_node.SELECTORS, (6, 7, 10), strict=True):
        names = [f"case_{i}" for i in range(count)]
        content = "".join(f"test('{n}', () => {{}});\n" for n in names).encode()
        files[path] = content
        hashes[path] = hashlib.sha256(content).hexdigest()
        nodes.extend(
            {"file": path, "name_sha256": hashlib.sha256(n.encode()).hexdigest()} for n in names
        )
    package = {"dependencies": {"react": "19.3.1"}}
    files["frontend/package.json"] = json.dumps(package).encode()
    files["frontend/package-lock.json"] = json.dumps(
        {
            "lockfileVersion": 3,
            "packages": {
                "": package,
                "node_modules/react": {
                    "resolved": "https://registry.npmjs.org/react/-/react-19.3.1.tgz",
                    "integrity": "sha512-" + "A" * 86 + "==",
                },
            },
        }
    ).encode()
    files["frontend/tsconfig.json"] = b"{}"
    files[ci_node.CONTRACT_PATH] = json.dumps(
        {
            "protocol_version": ci_node.PROTOCOL,
            "toolchain": ci_node.TOOLS,
            "selectors": ci_node.SELECTORS,
            "max_tests": 23,
            "expected_nodes": nodes,
            "test_files_sha256": hashes,
            "review_note": "synthetic explicitly reviewed contract",
        }
    ).encode()
    return files


def write_files(root, files):
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def plan_for(files):
    plan = {"status": "ready", "lanes": [ci_node.build_node_lane(files)]}
    plan["plan_digest"] = ci_node.digest(plan)
    return plan


def result_for(lane):
    return {
        "schema_version": "docmind-ci-node-results-v1",
        "nodes": [
            {**n, "status": "passed", "skip": False, "todo": False, "failure_type": None}
            for n in lane["expected_nodes"]
        ],
        "denied_network": 0,
        "denied_subprocess": 0,
        "unplanned_events": 0,
        "status": "passed",
    }


def test_review_binds_all_sources_tooling_and_distinct_cases(tmp_path):
    files = fixture_files()
    write_files(tmp_path, files)
    plan = plan_for(files)
    lane = ci_node.validate_node_lane(plan, "node", tmp_path)
    assert lane["max_tests"] == 23 and len(lane["expected_nodes"]) == 23
    assert ci_node.CONTROLLERS <= lane["expected_files_sha256"].keys()
    (tmp_path / "frontend/tsconfig.json").write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(ValueError):
        ci_node.validate_node_lane(plan, "node", tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("selectors", ["frontend/src/lib/*.test.ts"]),
        ("max_tests", 0),
        ("max_tests", 24),
        ("build", False),
        ("toolchain", {"node": "24.0.0", "npm": "11.13.0"}),
        ("expected_nodes", []),
        ("inputs_digest", "0" * 64),
        ("selection_digest", "0" * 64),
    ],
)
def test_caller_cannot_expand_or_downgrade_fixed_task(tmp_path, field, value):
    files = fixture_files()
    write_files(tmp_path, files)
    plan = plan_for(files)
    plan["lanes"][0][field] = value
    plan["plan_digest"] = ci_node.digest({k: v for k, v in plan.items() if k != "plan_digest"})
    with pytest.raises(ValueError):
        ci_node.validate_node_lane(plan, "node", tmp_path)


def test_new_frontend_input_and_test_edits_require_review(tmp_path):
    files = fixture_files()
    write_files(tmp_path, files)
    plan = plan_for(files)
    (tmp_path / "frontend/new.ts").write_text("export const changed = true", encoding="utf-8")
    with pytest.raises(ValueError, match="input_set"):
        ci_node.validate_node_lane(plan, "node", tmp_path)
    files[ci_node.SELECTORS[0]] += b"test('new_case', () => {});\n"
    with pytest.raises(ValueError, match="review_changed"):
        ci_node.build_node_lane(files)


@pytest.mark.parametrize(
    "relative",
    [
        ".env",
        ".env.example",
        "frontend/.env.production",
        "data/log",
        ".git/config",
        "frontend/node_modules/pkg/index.js",
        "../escape",
        "C:/secret",
        "frontend\\escape",
    ],
)
def test_source_does_not_read_secret_runtime_or_noncanonical_paths(tmp_path, relative):
    with pytest.raises((ValueError, OSError)):
        ci_node.source_path(tmp_path, relative)


def test_source_rejects_reparse_points_without_following(tmp_path, monkeypatch):
    path = tmp_path / "file.ts"
    path.write_text("", encoding="utf-8")
    original = Path.lstat

    def fake_lstat(self):
        info = original(self)
        if self == path:
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
        return info

    monkeypatch.setattr(Path, "lstat", fake_lstat)
    with pytest.raises(ValueError, match="reparse"):
        ci_node.source_path(tmp_path, "file.ts")


@pytest.mark.parametrize(
    "url",
    [
        "https://registry.npmmirror.com/react.tgz",
        "https://registry.npmjs.org.evil.test/x",
        "http://registry.npmjs.org/x",
        "https://token@registry.npmjs.org/x",
        "https://registry.npmjs.org/x?token=sensitive",
    ],
)
def test_lock_only_allows_official_integrity_bound_tarballs(url):
    files = fixture_files()
    lock = json.loads(files["frontend/package-lock.json"])
    lock["packages"]["node_modules/react"]["resolved"] = url
    with pytest.raises(ValueError):
        ci_node.validate_lock(json.dumps(lock).encode(), files["frontend/package.json"])


def test_lock_requires_exact_direct_dependencies_and_integrity():
    files = fixture_files()
    ci_node.validate_lock(files["frontend/package-lock.json"], files["frontend/package.json"])
    package = json.dumps({"dependencies": {"react": "^19.3.1"}}).encode()
    with pytest.raises(ValueError):
        ci_node.validate_lock(files["frontend/package-lock.json"], package)


@pytest.mark.parametrize(
    "mutation", ["zero", "skip", "todo", "duplicate", "network", "subprocess", "unknown"]
)
def test_results_fail_closed_and_never_forward_exception_text(mutation):
    lane = ci_node.build_node_lane(fixture_files())
    result = result_for(lane)
    result["stdout"] = "sensitive assertion stdout"
    result["nodes"][0]["message"] = "private token"
    if mutation == "zero":
        result["nodes"] = []
    elif mutation == "duplicate":
        result["nodes"][1] = result["nodes"][0]
    elif mutation == "unknown":
        result["nodes"][0]["file"] = "unplanned.test.ts"
    elif mutation in {"skip", "todo"}:
        result["nodes"][0][mutation] = True
    else:
        result["denied_" + mutation] = 1
    try:
        safe = ci_node.validate_results(result, lane)
    except ValueError:
        return
    assert safe["status"] == "failed"
    assert "private token" not in json.dumps(safe) and "stdout" not in json.dumps(safe)


def test_failure_type_is_allowlisted_and_safe_identity_is_preserved():
    lane = ci_node.build_node_lane(fixture_files())
    result = result_for(lane)
    result["nodes"][0].update(status="failed", failure_type="secret: actual_token")
    safe = ci_node.validate_results(result, lane)
    assert safe["nodes"][0]["failure_type"] == "Error"
    assert "actual_token" not in json.dumps(safe)


def test_build_manifest_binds_real_files_and_rejects_secret_fixture(tmp_path):
    (tmp_path / "index.html").write_text("<script src='/assets/app.js'></script>", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/app.js").write_text("console.log('app');", encoding="utf-8")
    manifest = ci_node.build_manifest(tmp_path)
    assert len(manifest["files"]) == 2 and manifest["manifest_sha256"] == ci_node.digest(
        manifest["files"]
    )
    (tmp_path / "assets/app.js").write_text("const leaked = 'access-secret'", encoding="utf-8")
    with pytest.raises(ValueError, match="secret_literal"):
        ci_node.build_manifest(tmp_path)


def test_timeout_has_no_raw_output_and_never_uses_shell(tmp_path, monkeypatch):
    calls = []

    def timeout(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.TimeoutExpired(command, 1, output=b"private output")

    monkeypatch.setattr(subprocess, "run", timeout)
    assert (
        ci_node.run_fixed(["fixed-node", "fixed-test.ts"], cwd=tmp_path, env={}, timeout=1) == 124
    )
    assert calls[0][1]["stdout"] == subprocess.DEVNULL
    assert calls[0][1].get("shell", False) is False


def test_reporter_one_synthetic_child_guards_network_children_and_redacts(tmp_path):
    """One real Node invocation; no current/historical frontend tests are run."""
    node = shutil.which("node")
    if not node:
        pytest.fail("Node is required for the single synthetic boundary check")
    reporter = Path(ci_node.__file__).resolve().parents[1] / ci_node.REPORTER_PATH
    test = tmp_path / "synthetic.test.mjs"
    test.write_text(
        "import test from 'node:test'; import assert from 'node:assert/strict';\n"
        "import {spawnSync} from 'node:child_process'; import net from 'node:net';\n"
        "test('fixed safe name', () => {\n"
        "assert.throws(() => net.connect(443, 'example.com'));\n"
        "assert.throws(() => spawnSync(process.execPath, ['--version']));\n"
        "throw new Error('private-assertion-token'); });\n",
        encoding="utf-8",
    )
    expected = {
        "file": "synthetic.test.mjs",
        "name_sha256": hashlib.sha256(b"fixed safe name").hexdigest(),
    }
    output = tmp_path / "result.json"
    contract = tmp_path / "contract.json"
    contract.write_text(
        json.dumps(
            {
                "source_root": str(tmp_path),
                "result_file": str(output),
                "max_tests": 1,
                "expected_nodes": [expected],
            }
        ),
        encoding="utf-8",
    )
    env = ci_node.clean_environment(dict(os.environ))
    env.update(DOCMIND_CI_NODE_CONTRACT=str(contract), TEMP=str(tmp_path), TMP=str(tmp_path))
    code = ci_node.run_fixed(
        [
            node,
            "--permission",
            "--allow-fs-read=" + str(tmp_path),
            "--allow-fs-read=" + str(reporter),
            "--allow-fs-write=" + str(output),
            "--import",
            reporter.as_uri(),
            "--no-addons",
            "--test",
            "--test-isolation=none",
            "--test-reporter",
            reporter.as_uri(),
            test.name,
        ],
        cwd=tmp_path,
        env=env,
        timeout=20,
    )
    assert code != 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert (
        result["status"] == "failed"
        and result["denied_network"] == 1
        and result["denied_subprocess"] == 1
    )
    assert result["nodes"][0]["name_sha256"] == expected["name_sha256"]
    assert "private-assertion-token" not in output.read_text(encoding="utf-8")


def test_runner_fixed_stages_cleanup_and_local_identity(tmp_path, monkeypatch):
    files = fixture_files()
    write_files(tmp_path, files)
    plan = plan_for(files)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    node, npm = tmp_path / "fixed-node", tmp_path / "fixed-npm"
    node.write_bytes(b"node")
    npm.write_bytes(b"npm")
    monkeypatch.setattr(
        ci_node, "snapshot_source", lambda root, manifest, dest: write_files(dest, files)
    )
    monkeypatch.setattr(
        ci_node,
        "toolchain",
        lambda env: (
            node,
            npm,
            {
                "versions": ci_node.TOOLS,
                "node_sha256": ci_node.digest_file(node),
                "npm_cli_sha256": ci_node.digest_file(npm),
            },
        ),
    )
    commands = []

    def fake_run(command, *, cwd, env, timeout):
        commands.append(command)
        run_dir = cwd.parent.parent
        if "ci" in command:
            os_arch = "win32-x64" if os.name == "nt" else "linux-x64"
            compiler_name = "tsc.exe" if os.name == "nt" else "tsc"
            compiler = cwd / f"node_modules/@typescript/typescript-{os_arch}/lib" / compiler_name
            compiler.parent.mkdir(parents=True)
            compiler.write_bytes(b"reviewed prebuilt")
        if "--outDir" in command:
            build = Path(command[command.index("--outDir") + 1])
            (build / "index.html").write_text("<script src='app.js'></script>", encoding="utf-8")
            (build / "app.js").write_text("console.log(1)", encoding="utf-8")
        if "--test" in command:
            (run_dir / "node-results.json").write_text(
                json.dumps(result_for(plan["lanes"][0])), encoding="utf-8"
            )
        assert "NODE_OPTIONS" not in env and "OPENAI_API_KEY" not in env
        return 0

    monkeypatch.setattr(ci_node, "run_fixed", fake_run)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    receipt = ci_node.run_lane(
        plan_path, "node", manifest_path, tmp_path / "data/out", root=tmp_path
    )
    assert receipt["status"] == "passed" and receipt["result"]["passed"] == 23
    assert receipt["build"]["status"] == "passed" and receipt["cleanup"]["status"] == "passed"
    assert (
        receipt["identity"]["execution_location"] == "local"
        and receipt["boundary"]["os_network_sandbox"] is False
    )
    assert len(commands) == 5 and "--ignore-scripts" in commands[0]
    assert all("--allow-child-process" not in c and "run" not in c for c in commands)
    output = next((tmp_path / "data/out").glob("run-*"))
    assert not (output / "source").exists() and not (output / "node-contract.json").exists()


def test_cleanup_requires_exact_owner_and_never_deletes_unowned_data(tmp_path):
    output = tmp_path / "data/node"
    run = output / ("run-" + "a" * 32)
    source = run / "source"
    source.mkdir(parents=True)
    (source / "keep.txt").write_text("owned input", encoding="utf-8")
    with pytest.raises(OSError):
        ci_node.cleanup_runs(output, root=tmp_path)
    owner = {
        "schema_version": "docmind-ci-node-owner-v1",
        "root": str(tmp_path.resolve()),
        "run_id": run.name,
        "output_dir": str(output.resolve()),
    }
    (run / "owner.json").write_text(
        json.dumps({**owner, "root": "different-root"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="owner_mismatch"):
        ci_node.cleanup_runs(output, root=tmp_path)
    assert (source / "keep.txt").exists()
    (run / "owner.json").write_text(json.dumps(owner), encoding="utf-8")
    assert ci_node.cleanup_runs(output, root=tmp_path) == {"status": "passed", "runs_cleaned": 1}
    assert not source.exists() and (run / "owner.json").exists()


def test_cloud_identity_requires_complete_safe_fields():
    assert ci_node.execution_identity({})["execution_location"] == "local"
    with pytest.raises(ValueError):
        ci_node.execution_identity({"GITHUB_ACTIONS": "true"})
    with pytest.raises(ValueError):
        ci_node.execution_identity({"GITHUB_REPOSITORY": "private token: do not publish"})
    identity = ci_node.execution_identity(
        {
            "GITHUB_ACTIONS": "true",
            "GITHUB_RUN_ID": "123",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_JOB": "node",
            "GITHUB_SHA": "a" * 40,
            "GITHUB_REPOSITORY": "example/docmind",
        }
    )
    assert identity["execution_location"] == "cloud"


@pytest.mark.parametrize(
    "selected,expected_count",
    [
        ([ci_node.SELECTORS[0]], 6),
        ([ci_node.SELECTORS[1]], 7),
        ([ci_node.SELECTORS[2]], 10),
        ([ci_node.SELECTORS[2], ci_node.SELECTORS[0]], 16),
    ],
)
def test_node_subset_retains_every_approved_case_per_file(tmp_path, selected, expected_count):
    files = fixture_files()
    write_files(tmp_path, files)
    full = ci_node.build_node_lane(files)
    lane = ci_node.build_node_lane(files, selectors=selected)
    expected_paths = [path for path in ci_node.SELECTORS if path in selected]
    assert lane["selectors"] == expected_paths and lane["max_tests"] == expected_count
    assert lane["expected_nodes"] == [
        node for node in full["expected_nodes"] if node["file"] in selected
    ]
    assert lane["inputs_digest"] == full["inputs_digest"]
    assert lane["selection_digest"] != full["selection_digest"]
    assert lane["build"] is True
    plan = {"status": "ready", "lanes": [lane]}
    plan["plan_digest"] = ci_node.digest(plan)
    assert ci_node.validate_node_lane(plan, "node", tmp_path)["max_tests"] == expected_count
    lane["expected_nodes"] = lane["expected_nodes"][:-1]
    lane["max_tests"] -= 1
    lane["selection_digest"] = ci_node.digest(
        {"selectors": lane["selectors"], "expected_nodes": lane["expected_nodes"]}
    )
    plan["plan_digest"] = ci_node.digest({k: v for k, v in plan.items() if k != "plan_digest"})
    with pytest.raises(ValueError, match="contract_mismatch"):
        ci_node.validate_node_lane(plan, "node", tmp_path)


@pytest.mark.parametrize(
    "selected",
    [
        [],
        [ci_node.SELECTORS[0]] * 2,
        ["frontend/src/lib/*.test.ts"],
        ["frontend/src/lib/auth.test.ts::case_0"],
        [ci_node.PENDING_SELECTOR],
        ["frontend/src/lib/unknown.test.ts"],
        "auth",
        [None],
    ],
)
def test_node_subset_rejects_empty_duplicate_patterns_and_unreviewed_files(selected):
    with pytest.raises(ValueError, match="reviewed_file_subset"):
        ci_node.build_node_lane(fixture_files(), selectors=selected)


def test_node_subset_future_file_requires_exact_reviewed_hash_and_identities():
    files = fixture_files()
    files[ci_node.PENDING_SELECTOR] = b"test('public runtime config', () => {});\n"
    with pytest.raises(ValueError, match="reviewed_file_subset"):
        ci_node.build_node_lane(files, selectors=[ci_node.PENDING_SELECTOR])
    contract = json.loads(files[ci_node.CONTRACT_PATH])
    contract["selectors"].append(ci_node.PENDING_SELECTOR)
    contract["max_tests"] += 1
    contract["test_files_sha256"][ci_node.PENDING_SELECTOR] = hashlib.sha256(
        files[ci_node.PENDING_SELECTOR]
    ).hexdigest()
    node = {
        "file": ci_node.PENDING_SELECTOR,
        "name_sha256": hashlib.sha256(b"public runtime config").hexdigest(),
    }
    contract["expected_nodes"].append(node)
    files[ci_node.CONTRACT_PATH] = json.dumps(contract).encode()
    lane = ci_node.build_node_lane(files, selectors=[ci_node.PENDING_SELECTOR])
    assert lane["max_tests"] == 1 and lane["expected_nodes"] == [node]
    files[ci_node.PENDING_SELECTOR] += b"test('unreviewed extra', () => {});\n"
    with pytest.raises(ValueError, match="source_review_changed"):
        ci_node.build_node_lane(files, selectors=[ci_node.PENDING_SELECTOR])


def test_build_workspace_marker_has_fixed_path_content_and_hash(tmp_path):
    record = ci_node.prepare_build_workspace(tmp_path)
    marker = tmp_path / "pnpm-workspace.yaml"
    assert marker.read_bytes() == b"packages:\n  - 'frontend'\n"
    assert record == {
        "path": "pnpm-workspace.yaml",
        "sha256": hashlib.sha256(marker.read_bytes()).hexdigest(),
        "derivation": "fixed_controller_workspace_boundary_v1",
    }
    assert not (tmp_path / "frontend").exists()


def test_build_workspace_marker_collision_fails_without_overwriting(tmp_path):
    marker = tmp_path / "pnpm-workspace.yaml"
    marker.write_bytes(b"existing audited workspace")
    with pytest.raises(FileExistsError):
        ci_node.prepare_build_workspace(tmp_path)
    assert marker.read_bytes() == b"existing audited workspace"


def test_build_workspace_marker_collision_with_directory_fails_closed(tmp_path):
    (tmp_path / "pnpm-workspace.yaml").mkdir()
    with pytest.raises(OSError):
        ci_node.prepare_build_workspace(tmp_path)
    assert (tmp_path / "pnpm-workspace.yaml").is_dir()


def test_build_manifest_public_config_requires_exact_audited_source_hash(tmp_path):
    (tmp_path / "index.html").write_text("<script src='app.js'></script>", encoding="utf-8")
    (tmp_path / "app.js").write_text("console.log('bounded')", encoding="utf-8")
    config = {
        "environment": "development",
        "public_origin": "http://127.0.0.1:5173",
        "oidc_authority": "http://127.0.0.1:18080/realms/docmind",
        "oidc_client_id": "docmind-browser",
    }
    path = tmp_path / "workspace-config.json"
    path.write_bytes(ci_node.canonical(config))
    sha = ci_node.digest_file(path)
    with pytest.raises(ValueError, match="not_bound"):
        ci_node.build_manifest(tmp_path)
    result = ci_node.build_manifest(tmp_path, public_config_sha256=sha)
    assert len(result["files"]) == 3
    path.write_bytes(ci_node.canonical({**config, "secret": "must-not-be-public"}))
    with pytest.raises(ValueError, match="not_bound"):
        ci_node.build_manifest(tmp_path, public_config_sha256=sha)
    with pytest.raises(ValueError, match="fields_not_allowed"):
        ci_node.build_manifest(tmp_path, public_config_sha256=ci_node.digest_file(path))
    path.unlink()
    (tmp_path / "unreviewed.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected_build_artifact"):
        ci_node.build_manifest(tmp_path, public_config_sha256=sha)
