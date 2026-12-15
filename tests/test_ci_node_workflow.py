"""Node controller integration contracts; mocked collaborators, no install or external requests."""

import copy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import audit_repository, ci_node, ci_run
from scripts import ci_workflow as workflow
from scripts.ci_plan import SCHEMA, seal

GITHUB_FIELDS = (
    "GITHUB_ACTIONS",
    "GITHUB_RUN_ID",
    "GITHUB_RUN_ATTEMPT",
    "GITHUB_JOB",
    "GITHUB_SHA",
    "GITHUB_REPOSITORY",
)
HEAD = "a" * 40


@pytest.fixture
def task(monkeypatch):
    for key in GITHUB_FIELDS:
        monkeypatch.delenv(key, raising=False)
    nodes = [
        {
            "file": ci_node.SELECTORS[i % 3],
            "name_sha256": hashlib.sha256(str(i).encode()).hexdigest(),
        }
        for i in range(23)
    ]
    lane = {
        "lane": "node",
        "protocol_version": ci_node.PROTOCOL,
        "build": True,
        "selectors": ci_node.SELECTORS,
        "expected_nodes": nodes,
        "max_tests": 23,
        "required_capabilities": [],
        "toolchain": ci_node.TOOLS,
        "inputs_digest": "b" * 64,
        "selection_digest": "c" * 64,
    }
    plan = seal({"schema_version": SCHEMA, "status": "ready", "mode": "affected", "lanes": [lane]})
    receipt = {
        "schema_version": "docmind-ci-node-run-v1",
        "protocol_version": ci_node.PROTOCOL,
        "lane": "node",
        "status": "passed",
        "plan_digest": plan["plan_digest"],
        "inputs_digest": lane["inputs_digest"],
        "selection_digest": lane["selection_digest"],
        "selectors": lane["selectors"],
        "violations": [],
        "identity": {"execution_location": "local", **dict.fromkeys(GITHUB_FIELDS)},
        "stages": {key: 0 for key in ("install", "typecheck", "typecheck_tests", "build", "test")},
        "cleanup": {"status": "passed", "snapshot_removed": True, "temporary_files_removed": True},
        "build": {
            "status": "passed",
            "manifest_sha256": "d" * 64,
            "total_bytes": 100,
            "files_count": 2,
        },
        "toolchain": {
            "versions": ci_node.TOOLS,
            "node_sha256": "e" * 64,
            "npm_cli_sha256": "f" * 64,
        },
        "derived_build_workspace": {
            "path": ci_node.WORKSPACE_MARKER_PATH,
            "sha256": hashlib.sha256(ci_node.WORKSPACE_MARKER_CONTENT).hexdigest(),
            "derivation": "fixed_controller_workspace_boundary_v1",
        },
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
        "result": {
            "schema_version": "docmind-ci-node-results-v1",
            "status": "passed",
            "collected": 23,
            "passed": 23,
            "failed": 0,
            "failure_type_counts": {},
            "skipped": 0,
            "todo": 0,
            "violations": [],
            "nodes": [
                {**row, "status": "passed", "skip": False, "todo": False, "failure_type": None}
                for row in nodes
            ],
        },
    }
    return plan, lane, receipt


def test_node_lane_needs_no_backend_services_and_keeps_fixed_protocol(task):
    plan, lane, _ = task
    lanes, capabilities = workflow.plan_lanes(plan)
    assert lanes == [lane] and capabilities == []
    for mutation in (
        {"build": False},
        {"protocol_version": "unknown"},
        {"selectors": ["frontend/src/**/*.test.ts"]},
        {"toolchain": {"node": "25", "npm": "12"}},
        {"required_capabilities": ["s3"]},
    ):
        broken = copy.deepcopy(plan)
        broken["lanes"][0].update(mutation)
        broken.pop("plan_digest")
        seal(broken)
        with pytest.raises(workflow.WorkflowError):
            workflow.plan_lanes(broken)


@pytest.mark.parametrize(
    "case",
    [
        "zero",
        "skipped",
        "todo",
        "wrong_node",
        "bad_cleanup",
        "no_build",
        "wrong_identity",
        "failed_stage",
        "wrong_input",
        "false_boundary",
    ],
)
def test_success_requires_real_tests_build_cleanup_and_identity(task, case):
    plan, lane, receipt = task
    if case == "zero":
        receipt["result"].update(nodes=[], collected=0, passed=0)
    elif case == "skipped":
        receipt["result"]["nodes"][0]["skip"] = True
    elif case == "todo":
        receipt["result"]["nodes"][0]["todo"] = True
    elif case == "wrong_node":
        receipt["result"]["nodes"][0]["name_sha256"] = "0" * 64
    elif case == "bad_cleanup":
        receipt["cleanup"]["snapshot_removed"] = False
    elif case == "no_build":
        receipt["build"]["status"] = "failed"
    elif case == "wrong_identity":
        receipt["identity"]["execution_location"] = "cloud"
    elif case == "failed_stage":
        receipt["stages"]["install"] = 1
    elif case == "wrong_input":
        receipt["inputs_digest"] = "0" * 64
    else:
        receipt["boundary"]["os_network_sandbox"] = True
    with pytest.raises(workflow.WorkflowError, match="node_receipt_contract_failed"):
        workflow.validate_node_receipt(receipt, plan, lane)


def test_receipt_projection_drops_raw_errors_tokens_and_arbitrary_fields(task, tmp_path):
    plan, lane, receipt = task
    receipt["raw_log"] = "FIXTURE_SECRET"
    receipt["result"]["nodes"][0]["stdout"] = "FIXTURE_SECRET"
    receipt["build"]["source"] = "FIXTURE_SECRET"
    safe = workflow.validate_node_receipt(receipt, plan, lane, tmp_path)
    assert "FIXTURE_SECRET" not in json.dumps(safe)
    assert safe["boundary"]["os_network_sandbox"] is False
    (tmp_path / "source").mkdir()
    with pytest.raises(workflow.WorkflowError):
        workflow.validate_node_receipt(receipt, plan, lane, tmp_path)


def test_cloud_receipt_binds_current_github_identity(task, monkeypatch):
    plan, lane, receipt = task
    values = {
        "GITHUB_ACTIONS": "true",
        "GITHUB_RUN_ID": "12345",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_JOB": "affected",
        "GITHUB_SHA": HEAD,
        "GITHUB_REPOSITORY": "example/docmind",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    receipt["identity"] = {"execution_location": "cloud", **values}
    assert workflow.validate_node_receipt(receipt, plan, lane)["identity"] == receipt["identity"]
    receipt["identity"]["GITHUB_RUN_ID"] = "99999"
    with pytest.raises(workflow.WorkflowError):
        workflow.validate_node_receipt(receipt, plan, lane)


def prepare_execution(monkeypatch, root, task):
    plan, _, receipt = task
    monkeypatch.setattr(
        workflow, "event_plan", lambda *args: {"mode": "affected", "head": HEAD, "base": "b" * 40}
    )
    monkeypatch.setattr(
        audit_repository,
        "audit_repository",
        lambda root: ({"status": "ready_for_review", "counts": {}}, {"files": []}),
    )
    monkeypatch.setattr(workflow, "audit_head_tree", lambda *args: {"status": "passed"})
    monkeypatch.setattr(workflow, "run_static_checks", lambda *args: {"status": "not_required"})

    def planner(*args, **kwargs):
        workflow.save(root / workflow.OUTPUT / "plan.json", plan)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(workflow.subprocess, "run", planner)
    monkeypatch.setattr(
        ci_run, "run_lane", Mock(side_effect=AssertionError("Python runner received Node"))
    )
    run = Mock(return_value=receipt)
    monkeypatch.setattr(ci_node, "run_lane", run)
    return run


def test_workflow_dispatches_node_and_always_cleans_owned_interrupted_runs(
    task, tmp_path, monkeypatch
):
    runner = prepare_execution(monkeypatch, tmp_path, task)
    result = workflow.execute({}, "push", HEAD, tmp_path)
    assert result["status"] == "passed" and result["completed"] == ["node"]
    assert runner.call_args.kwargs["root"] == tmp_path
    cleanup = Mock(return_value={"status": "passed", "runs_cleaned": 1})
    monkeypatch.setattr(ci_node, "cleanup_runs", cleanup)
    assert workflow.cleanup(tmp_path)["node"]["runs_cleaned"] == 1
    cleanup.assert_called_once_with(tmp_path / workflow.OUTPUT / "lanes/node", root=tmp_path)


def test_failed_node_receipt_keeps_workflow_failed_and_cleanup_required(
    task, tmp_path, monkeypatch
):
    task[2]["cleanup"]["status"] = "failed"
    prepare_execution(monkeypatch, tmp_path, task)
    with pytest.raises(workflow.WorkflowError, match="bounded_ci_execution_failed"):
        workflow.execute({}, "push", HEAD, tmp_path)
    state = workflow.read(tmp_path / workflow.OUTPUT / "state.json")
    assert state["status"] == "failed" and state["node_start_attempted"] is True
    assert state["completed"] == []


@pytest.mark.parametrize("tamper", [None, "build", "node-results", "public-config", "derived"])
def test_artifact_tail_publishes_only_projected_node_evidence(task, tmp_path, monkeypatch, tamper):
    plan, _, receipt = task
    output = tmp_path / workflow.OUTPUT
    workflow.save(
        output / "state.json", {"status": "passed", "planned": ["node"], "completed": ["node"]}
    )
    workflow.save(
        output / "audit.json", {"status": "ready_for_review", "counts": {}, "raw": "SECRET"}
    )
    workflow.save(output / "head-tree-audit.json", {"status": "passed"})
    workflow.save(output / "cleanup.json", {"status": "passed"})
    workflow.save(output / "static-checks.json", {"status": "not_required"})
    workflow.save(output / "plan.json", plan)
    run = output / "lanes/node/run-fixture"
    receipt["raw"] = "SECRET"
    (run / "build").mkdir(parents=True)
    (run / "build/index.html").write_text("<script src='index.js'></script>")
    (run / "build/index.js").write_text("export const value = 1;")
    config = json.dumps(
        {
            "environment": "production",
            "public_origin": "https://kb.example.test",
            "oidc_authority": "https://id.example.test/realms/docmind",
            "oidc_client_id": "browser",
        }
    ).encode()
    public_config_sha256 = hashlib.sha256(config).hexdigest()
    (run / "build/workspace-config.json").write_bytes(config)
    plan["lanes"][0]["expected_files_sha256"] = {
        "frontend/public/workspace-config.json": public_config_sha256,
    }
    plan.pop("plan_digest")
    seal(plan)
    receipt["plan_digest"] = plan["plan_digest"]
    workflow.save(output / "plan.json", plan)
    manifest = ci_node.build_manifest(run / "build", public_config_sha256=public_config_sha256)
    receipt["build"].update({key: manifest[key] for key in ("manifest_sha256", "total_bytes")})
    receipt["build"]["files_count"] = len(manifest["files"])
    workflow.save(run / "receipt.json", receipt)
    workflow.save(run / "build-manifest.json", manifest)
    workflow.save(
        run / "node-results.json",
        {
            **receipt["result"],
            "denied_network": 0,
            "denied_subprocess": 0,
            "unplanned_events": 0,
        },
    )
    (run / "raw.log").write_text("SECRET")
    monkeypatch.setattr(ci_node, "validate_node_lane", lambda *args: plan["lanes"][0])
    if tamper:
        if tamper == "build":
            (run / "build/index.js").write_text("export const value = 2;")
        elif tamper == "node-results":
            result = workflow.read(run / "node-results.json")
            result["nodes"][0]["skip"] = True
            workflow.save(run / "node-results.json", result)
        elif tamper == "public-config":
            (run / "build/workspace-config.json").write_bytes(config + b" ")
        else:
            receipt["derived_build_workspace"]["sha256"] = "0" * 64
            workflow.save(run / "receipt.json", receipt)
        with pytest.raises(workflow.WorkflowError, match="ci_tail_evidence_incomplete_or_failed"):
            workflow.artifacts(tmp_path)
        assert workflow.read(output / "artifacts/summary.json")["status"] == "failed"
        return
    assert workflow.artifacts(tmp_path)["status"] == "passed"
    names = {p.name for p in (output / "artifacts").iterdir()}
    assert names == {
        "audit.json",
        "head-tree-audit.json",
        "cleanup.json",
        "static-checks.json",
        "plan.json",
        "node-receipt.json",
        "node-junit.xml",
        "node-counts.json",
        "summary.json",
    }
    assert all("SECRET" not in p.read_text() for p in (output / "artifacts").iterdir())


def test_workflow_yaml_pins_node_npm_and_bounds_uploads():
    content = (workflow.ROOT / ".github/workflows/ci.yml").read_text()
    assert "actions/setup-node@53b83947a5a98c8d113130e565377fae1a50d02f" in content
    assert "node-version: '24.16.0'" in content and "npm@11.13.0" in content
    assert "package-manager-cache: false" in content and "npm ci" not in content
    assert "path: data/lesson26/workflow/artifacts/" in content


def test_document_only_execute_audits_sources_without_starting_a_lane(task, tmp_path, monkeypatch):
    plan = seal(
        {"schema_version": SCHEMA, "status": "no_tests_required", "mode": "affected", "lanes": []}
    )
    node = prepare_execution(monkeypatch, tmp_path, (plan, task[1], task[2]))
    audit = Mock(return_value=({"status": "ready_for_review", "counts": {}}, {"files": []}))
    head_audit = Mock(return_value={"status": "passed"})
    monkeypatch.setattr(audit_repository, "audit_repository", audit)
    monkeypatch.setattr(workflow, "audit_head_tree", head_audit)
    assert workflow.execute({}, "push", HEAD, tmp_path)["status"] == "no_tests_required"
    audit.assert_called_once_with(tmp_path)
    head_audit.assert_called_once()
    node.assert_not_called()


def test_node_cleanup_rejects_state_path_outside_exact_lane(tmp_path, monkeypatch):
    output = tmp_path / workflow.OUTPUT
    workflow.save(
        output / "state.json",
        {
            "status": "failed",
            "node_start_attempted": True,
            "node_output_dir": str(tmp_path / "data/unrelated"),
        },
    )
    cleanup = Mock()
    monkeypatch.setattr(ci_node, "cleanup_runs", cleanup)
    with pytest.raises(workflow.WorkflowError, match="owned_runtime_cleanup_failed"):
        workflow.cleanup(tmp_path)
    cleanup.assert_not_called()
    assert workflow.read(output / "cleanup.json")["status"] == "failed"


def test_versioned_node_subset_tail_requires_all_cases_of_selected_file(task):
    plan, lane, receipt = task
    lane["selectors"] = [ci_node.SELECTORS[0]]
    lane["expected_nodes"] = [
        row for row in lane["expected_nodes"] if row["file"] == lane["selectors"][0]
    ]
    lane["max_tests"] = len(lane["expected_nodes"])
    plan.pop("plan_digest")
    seal(plan)
    receipt["plan_digest"] = plan["plan_digest"]
    receipt["selectors"] = lane["selectors"]
    receipt["result"]["nodes"] = [
        row for row in receipt["result"]["nodes"] if row["file"] == lane["selectors"][0]
    ]
    receipt["result"].update(collected=lane["max_tests"], passed=lane["max_tests"])
    assert workflow.plan_lanes(plan) == ([lane], [])
    safe = workflow.validate_node_receipt(receipt, plan, lane)
    assert safe["result"]["passed"] == lane["max_tests"] < 23
    receipt["result"]["nodes"].pop()
    with pytest.raises(workflow.WorkflowError):
        workflow.validate_node_receipt(receipt, plan, lane)
