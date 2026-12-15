"""Controller tests use in-memory collaborators; never start services or a provider."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import ci_environment, ci_run
from scripts import ci_workflow as workflow
from scripts.ci_plan import SCHEMA, seal

HEAD = "a" * 40
BASE = "b" * 40


def ready_plan(lanes=None, status="ready"):
    return seal(
        {
            "schema_version": SCHEMA,
            "status": status,
            "lanes": lanes
            if lanes is not None
            else [
                {
                    "lane": "unit",
                    "selectors": ["tests/test_ci_workflow.py"],
                    "required_capabilities": [],
                    "max_tests": 64,
                    "expected_files_sha256": {"tests/test_ci_workflow.py": "c" * 64},
                }
            ],
        }
    )


def stub_git(monkeypatch, count="1"):
    def invoke(root, *args):
        if args[0] == "rev-list":
            return count
        if args[0] == "ls-tree":
            return ""
        return HEAD if args == ("rev-parse", "HEAD") else args[-1].split("^")[0]

    monkeypatch.setattr(workflow, "git", invoke)


def push(before=BASE):
    return {"ref": "refs/heads/main", "before": before, "after": HEAD}


def fake_execution(monkeypatch, root, plan=None, fail_lane=None, runtime_failure=False):
    from scripts import audit_repository

    plan = plan or ready_plan()
    stub_git(monkeypatch)
    monkeypatch.setattr(
        audit_repository,
        "audit_repository",
        lambda root: (
            {"status": "ready_for_review", "counts": {"candidate_files": 1}},
            {"schema_version": 1, "files": []},
        ),
    )
    commands = []

    def planner(command, **kwargs):
        commands.append((command, kwargs))
        workflow.save(root / workflow.OUTPUT / "plan.json", plan)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(workflow.subprocess, "run", planner)
    prepare, up, readiness, run = Mock(), Mock(), Mock(), Mock()

    def own(run_id, *, root, capabilities):
        env = root / "data/lesson26" / ("env-" + run_id) / "ci.env"
        env.parent.mkdir(parents=True)
        env.write_text("fixture-local-value", encoding="utf-8")
        workflow.save(env.parent / "owner.json", {"root": str(root)})
        return {"env_file": str(env)}

    prepare.side_effect = own
    if runtime_failure:
        readiness.side_effect = RuntimeError("fixture-private-diagnostic")

    def run_one(plan_path, name, source_manifest, output_dir, environment, *, root):
        row = {"nodeid": "tests/test_ci_workflow.py::test_fixture", "status": "passed"}
        receipt = {
            "schema_version": "docmind-ci-run-v1",
            "lane": name,
            "plan_digest": plan["plan_digest"],
            "status": "failed" if name == fail_lane else "passed",
            "result": {"status": "passed", "nodes": [row], "collected": 1, "passed": 1},
        }
        workflow.save(output_dir / "run-fixture/receipt.json", receipt)
        (output_dir / "run-fixture/source").mkdir()
        (output_dir / "run-fixture/source/private-file").write_text("fixture-private-content")
        (output_dir / "run-fixture/raw.log").write_text("fixture-private-content")
        return receipt

    run.side_effect = run_one
    monkeypatch.setattr(ci_environment, "prepare", prepare)
    monkeypatch.setattr(ci_environment, "up", up)
    monkeypatch.setattr(ci_environment, "readiness", readiness)
    monkeypatch.setattr(ci_run, "run_lane", run)
    return SimpleNamespace(prepare=prepare, up=up, readiness=readiness, run=run, commands=commands)


def test_event_exact_sha_and_explicit_bootstrap(monkeypatch, tmp_path):
    stub_git(monkeypatch)
    assert workflow.event_plan(push(), "push", HEAD, tmp_path) == {
        "mode": "affected",
        "head": HEAD,
        "base": BASE,
    }
    assert workflow.event_plan(push("0" * 40), "push", HEAD, tmp_path)["mode"] == "bootstrap"
    pull = {"pull_request": {"head": {"sha": HEAD}, "base": {"sha": BASE, "ref": "main"}}}
    assert workflow.event_plan(pull, "pull_request", "c" * 40, tmp_path)["head"] == HEAD
    stub_git(monkeypatch, count="2")
    with pytest.raises(workflow.WorkflowError):
        workflow.event_plan(push("0" * 40), "push", HEAD, tmp_path)


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"mode": "auto"},
        {"mode": "affected", "base": "main"},
        {"mode": "affected", "base": "$(arbitrary)"},
        {"mode": "all"},
        {"mode": "bootstrap", "base": BASE},
    ],
)
def test_dispatch_rejects_implicit_base_or_shell_values(monkeypatch, tmp_path, inputs):
    stub_git(monkeypatch)
    with pytest.raises(workflow.WorkflowError):
        workflow.event_plan({"inputs": inputs}, "workflow_dispatch", HEAD, tmp_path)


def test_dispatch_affected_and_bootstrap(monkeypatch, tmp_path):
    stub_git(monkeypatch)
    for mode in ("auto", "affected"):
        selection = workflow.event_plan(
            {"inputs": {"mode": mode, "base": BASE}}, "workflow_dispatch", HEAD, tmp_path
        )
        assert selection == {"mode": "affected", "base": BASE, "head": HEAD}
    assert (
        workflow.event_plan({"inputs": {"mode": "bootstrap"}}, "workflow_dispatch", HEAD, tmp_path)[
            "mode"
        ]
        == "bootstrap"
    )


def test_plan_validation_fails_closed():
    plan = ready_plan()
    assert workflow.plan_lanes(plan)[1] == []
    for invalid in [
        ready_plan(lanes=[]),
        ready_plan(status="manual_plan_required"),
        ready_plan(lanes=[{"lane": "unit", "required_capabilities": ["s3"]}]),
        ready_plan(lanes=[{"lane": "storage", "required_capabilities": ["outside"]}]),
        ready_plan(lanes=[{"lane": "unit", "required_capabilities": []}] * 2),
        {**plan, "plan_digest": "tampered"},
    ]:
        with pytest.raises(workflow.WorkflowError):
            workflow.plan_lanes(invalid)


def test_execute_unit_and_artifacts_exclude_sensitive_paths(monkeypatch, tmp_path):
    collaborators = fake_execution(monkeypatch, tmp_path)
    result = workflow.execute(push(), "push", HEAD, tmp_path)
    assert result["status"] == "passed"
    collaborators.prepare.assert_not_called()
    assert collaborators.run.call_args.args[4] is None
    command, options = collaborators.commands[0]
    assert command[1:3] == ["-m", "scripts.ci_plan"]
    assert command[-2:] == ["--base", BASE]
    assert options["stdout"] == workflow.subprocess.DEVNULL
    assert workflow.cleanup(tmp_path)["status"] == "not_required"
    assert workflow.artifacts(tmp_path)["status"] == "passed"
    published = list((tmp_path / workflow.OUTPUT / "artifacts").iterdir())
    assert {path.name for path in published} == {
        "plan.json",
        "audit.json",
        "unit-receipt.json",
        "unit-junit.xml",
        "unit-counts.json",
        "cleanup.json",
        "summary.json",
        "static-checks.json",
        "head-tree-audit.json",
    }
    assert all("fixture-private-content" not in path.read_text() for path in published)


def test_execute_runtime_union_once_and_stop_on_first_failure(monkeypatch, tmp_path):
    lanes = [
        {"lane": "postgres", "required_capabilities": ["postgres"]},
        {"lane": "storage", "required_capabilities": ["postgres", "s3"]},
        {"lane": "retrieval", "required_capabilities": ["postgres", "qdrant"]},
    ]
    collaborators = fake_execution(monkeypatch, tmp_path, ready_plan(lanes), fail_lane="storage")
    with pytest.raises(workflow.WorkflowError):
        workflow.execute(push(), "push", HEAD, tmp_path)
    collaborators.prepare.assert_called_once()
    assert collaborators.prepare.call_args.kwargs["capabilities"] == ["postgres", "qdrant", "s3"]
    collaborators.up.assert_called_once()
    collaborators.readiness.assert_called_once()
    assert [call.args[1] for call in collaborators.run.call_args_list] == ["postgres", "storage"]
    state = workflow.read(tmp_path / workflow.OUTPUT / "state.json")
    assert state["status"] == "failed" and state["completed"] == ["postgres"]
    down = Mock()
    monkeypatch.setattr(ci_environment, "load_owned", lambda path: ({"root": str(tmp_path)}, {}))
    monkeypatch.setattr(ci_environment, "down", down)
    assert workflow.cleanup(tmp_path)["status"] == "passed"
    down.assert_called_once_with(Path(state["environment"]))
    with pytest.raises(workflow.WorkflowError):
        workflow.artifacts(tmp_path)
    assert (
        workflow.read(tmp_path / workflow.OUTPUT / "artifacts/summary.json")["status"] == "failed"
    )


def test_readiness_failure_keeps_cleanup_identity_and_redacts_cli(monkeypatch, tmp_path, capsys):
    collaborators = fake_execution(
        monkeypatch,
        tmp_path,
        ready_plan([{"lane": "postgres", "required_capabilities": ["postgres"]}]),
        runtime_failure=True,
    )
    event_file = tmp_path / "event.json"
    workflow.save(event_file, push())
    for key, value in {
        "GITHUB_EVENT_PATH": str(event_file),
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_SHA": HEAD,
    }.items():
        monkeypatch.setenv(key, value)
    assert workflow.main(["execute", "--root", str(tmp_path)]) == 1
    assert "fixture-private-diagnostic" not in capsys.readouterr().out
    assert workflow.read(tmp_path / workflow.OUTPUT / "state.json")["environment"]
    collaborators.run.assert_not_called()


def test_missing_receipt_and_unstarted_run_never_publish_green(tmp_path):
    with pytest.raises(workflow.WorkflowError):
        workflow.artifacts(tmp_path)
    assert (
        workflow.read(tmp_path / workflow.OUTPUT / "artifacts/summary.json")["status"] == "failed"
    )


def test_missing_completed_receipt_fails_even_when_body_says_passed(monkeypatch, tmp_path):
    fake_execution(monkeypatch, tmp_path)
    workflow.execute(push(), "push", HEAD, tmp_path)
    workflow.cleanup(tmp_path)
    receipt = next((tmp_path / workflow.OUTPUT / "lanes/unit").glob("run-*/receipt.json"))
    receipt.unlink()
    with pytest.raises(workflow.WorkflowError):
        workflow.artifacts(tmp_path)
    final = workflow.read(tmp_path / workflow.OUTPUT / "artifacts/summary.json")
    assert final["status"] == "failed"


def test_documentation_only_plan_is_explicit(monkeypatch, tmp_path):
    collaborators = fake_execution(
        monkeypatch, tmp_path, ready_plan(lanes=[], status="no_tests_required")
    )
    assert workflow.execute(push(), "push", HEAD, tmp_path)["status"] == "no_tests_required"
    collaborators.run.assert_not_called()
    collaborators.prepare.assert_not_called()
    workflow.cleanup(tmp_path)
    assert workflow.artifacts(tmp_path)["status"] == "no_tests_required"


def test_cleanup_rejects_unowned_paths(monkeypatch, tmp_path):
    workflow.save(
        tmp_path / workflow.OUTPUT / "state.json", {"environment": str(tmp_path / "ci.env")}
    )
    down = Mock()
    monkeypatch.setattr(ci_environment, "down", down)
    with pytest.raises(workflow.WorkflowError):
        workflow.cleanup(tmp_path)
    down.assert_not_called()


def test_missing_owner_after_start_attempt_cannot_claim_cleanup(tmp_path):
    workflow.save(
        tmp_path / workflow.OUTPUT / "state.json",
        {
            "environment": str(tmp_path / "data/lesson26/env-fixture/ci.env"),
            "runtime_start_attempted": True,
        },
    )
    with pytest.raises(workflow.WorkflowError):
        workflow.cleanup(tmp_path)
    assert workflow.read(tmp_path / workflow.OUTPUT / "cleanup.json")["status"] == "failed"


def test_workflow_has_pinned_bounded_always_cleanup():
    text = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
    assert "runs-on: ubuntu-24.04" in text and "timeout-minutes: 20" in text
    assert "contents: read" in text and "persist-credentials: false" in text
    assert "enable-cache: false" in text and "retention-days: 1" in text
    assert "pull_request_target" not in text and "secrets." not in text
    assert text.count("uses:") == 3
    for line in text.splitlines():
        if "uses:" in line:
            assert __import__("re").search(r"@[a-f0-9]{40} # v[67]$", line)
    assert "if: always()\n        run: .venv/bin/python -m scripts.ci_workflow cleanup" in text
    assert "if: always()\n        run: .venv/bin/python -m scripts.ci_workflow artifacts" in text


def reviewed_retry(monkeypatch, tmp_path, *, valid=True, file_present=True):
    accepted = ready_plan()
    collaborators = fake_execution(monkeypatch, tmp_path, accepted)
    original_git = workflow.git
    probes, commands = [], []

    def git_probe(root, *args):
        if args[:2] == ("cat-file", "-e"):
            probes.append(args)
            if not file_present:
                raise workflow.WorkflowError("git_revision_validation_failed")
            return ""
        return original_git(root, *args)

    def planner(command, **kwargs):
        commands.append(command)
        selected = (
            accepted
            if valid and len(commands) == 2
            else ready_plan(lanes=[], status="manual_plan_required")
        )
        workflow.save(tmp_path / workflow.OUTPUT / "plan.json", selected)
        return SimpleNamespace(returncode=0 if selected["status"] == "ready" else 2)

    monkeypatch.setattr(workflow, "git", git_probe)
    monkeypatch.setattr(workflow.subprocess, "run", planner)
    return collaborators, probes, commands


def test_reviewed_plan_retry_uses_fixed_committed_path(monkeypatch, tmp_path):
    collaborators, probes, commands = reviewed_retry(monkeypatch, tmp_path)
    assert workflow.execute(push(), "push", HEAD, tmp_path)["status"] == "passed"
    assert probes == [("cat-file", "-e", HEAD + ":deploy/ci/required-plan.json")]
    assert len(commands) == 2
    assert "--required-plan" not in commands[0]
    assert commands[1] == [*commands[0], "--required-plan", "deploy/ci/required-plan.json"]
    collaborators.run.assert_called_once()


@pytest.mark.parametrize("file_present", [True, False], ids=["stale_binding", "missing_file"])
def test_reviewed_plan_retry_invalid_binding_or_absent_file_fails(
    monkeypatch, tmp_path, file_present
):
    collaborators, probes, commands = reviewed_retry(
        monkeypatch, tmp_path, valid=False, file_present=file_present
    )
    with pytest.raises(workflow.WorkflowError):
        workflow.execute(push(), "push", HEAD, tmp_path)
    assert len(probes) == 1
    assert len(commands) == (2 if file_present else 1)
    collaborators.run.assert_not_called()
    collaborators.prepare.assert_not_called()
    assert workflow.read(tmp_path / workflow.OUTPUT / "state.json")["status"] == "failed"


def test_static_checks_select_only_bootstrap_or_existing_changed_python(monkeypatch, tmp_path):
    for relative in [*workflow.BOOTSTRAP_STATIC_FILES, "app/affected.py", "app/untouched.py"]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture\n", encoding="utf-8")
    calls = []

    def check(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout=b"[]" if "check" in command else b"fixture-private-format-output",
            stderr=b"fixture-private-stderr",
        )

    monkeypatch.setattr(workflow.subprocess, "run", check)
    bootstrap = workflow.run_static_checks(tmp_path, {"mode": "bootstrap"})
    assert bootstrap["requested_files"] == sorted(workflow.BOOTSTRAP_STATIC_FILES)
    normal = workflow.run_static_checks(
        tmp_path,
        {
            "mode": "affected",
            "changed_paths": ["app/affected.py", "app/deleted.py", "README.md"],
        },
    )
    assert normal["requested_files"] == ["app/affected.py"]
    docs = workflow.run_static_checks(
        tmp_path,
        {
            "mode": "affected",
            "status": "no_tests_required",
            "changed_paths": ["README.md"],
        },
    )
    assert docs["status"] == "not_required" and len(calls) == 4
    for index, (command, options) in enumerate(calls):
        requested = sorted(workflow.BOOTSTRAP_STATIC_FILES) if index < 2 else ["app/affected.py"]
        assert command[command.index("--") + 1 :] == requested
        assert options["timeout"] == 60 and options["capture_output"] is True
        assert "shell" not in options
    assert bootstrap["checks_passed"] == normal["checks_passed"] == 2
    assert "fixture-private" not in json.dumps([bootstrap, normal, docs])


def test_static_failure_blocks_runtime_and_persists_only_safe_fields(monkeypatch, tmp_path):
    source = tmp_path / "app/affected.py"
    source.parent.mkdir()
    source.write_text("# fixture\n", encoding="utf-8")
    initial = ready_plan([{"lane": "postgres", "required_capabilities": ["postgres"]}])
    plan = seal(
        {
            **{key: value for key, value in initial.items() if key != "plan_digest"},
            "mode": "affected",
            "changed_paths": ["app/affected.py"],
        }
    )
    collaborators = fake_execution(monkeypatch, tmp_path, plan)
    planner = workflow.subprocess.run

    def commands(command, **kwargs):
        if "scripts.ci_plan" in command:
            return planner(command, **kwargs)
        if "check" in command:
            return SimpleNamespace(
                returncode=1,
                stdout=json.dumps(
                    [
                        {
                            "code": "F401",
                            "filename": str(source),
                            "location": {"row": 2, "column": 3},
                            "message": "fixture-private-diagnostic",
                            "source": "fixture-private-source",
                            "fix": {"content": "fixture-private-fix"},
                        }
                    ]
                ).encode(),
                stderr=b"fixture-private-stderr",
            )
        return SimpleNamespace(returncode=1, stdout=b"fixture-private-format", stderr=b"")

    monkeypatch.setattr(workflow.subprocess, "run", commands)
    with pytest.raises(workflow.WorkflowError):
        workflow.execute(push(), "push", HEAD, tmp_path)
    collaborators.prepare.assert_not_called()
    collaborators.up.assert_not_called()
    collaborators.run.assert_not_called()
    report = workflow.read(tmp_path / workflow.OUTPUT / "static-checks.json")
    assert report["status"] == "failed" and report["checks_passed"] == 0
    assert report["findings"] == [{"code": "F401", "file": "app/affected.py", "line": 2, "col": 3}]
    assert "fixture-private" not in json.dumps(report)
    workflow.cleanup(tmp_path)
    with pytest.raises(workflow.WorkflowError):
        workflow.artifacts(tmp_path)
    artifact = tmp_path / workflow.OUTPUT / "artifacts/static-checks.json"
    assert artifact.exists() and "fixture-private" not in artifact.read_text()


def head_tree_fixture(tmp_path):
    source = tmp_path / "app/fixture.py"
    source.parent.mkdir()
    content = b"# reviewed fixture\n"
    source.write_bytes(content)
    oid = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
    manifest = {
        "files": [
            {
                "path": "app/fixture.py",
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
                "mode": "100644",
                "file_type": "regular",
            }
        ]
    }
    return source, manifest, "100644 blob " + oid + "\tapp/fixture.py\0"


def test_head_tree_exact_manifest_and_worktree_content_pass(monkeypatch, tmp_path):
    source, manifest, tree = head_tree_fixture(tmp_path)
    calls = []

    def tree_command(root, *args):
        calls.append(args)
        return tree

    monkeypatch.setattr(workflow, "git", tree_command)
    report = workflow.audit_head_tree(tmp_path, HEAD, manifest)
    assert report["status"] == "passed" and report["findings"] == []
    assert report["tracked_files"] == report["audited_files"] == 1
    assert calls == [("ls-tree", "-r", "-z", "--full-tree", HEAD)]
    source.write_text("# changed content\n", encoding="utf-8")
    with pytest.raises(workflow.WorkflowError):
        workflow.audit_head_tree(tmp_path, HEAD, manifest)


def test_head_tree_rejects_excluded_unknown_and_special_tracked_entries(monkeypatch, tmp_path):
    _, manifest, allowed = head_tree_fixture(tmp_path)
    for relative, metadata, expected in [
        (".env", "100644 blob", "tracked_path_excluded_or_unknown"),
        ("data/fixture-private.txt", "100644 blob", "tracked_path_excluded_or_unknown"),
        ("unknown-private.pem", "100644 blob", "tracked_path_excluded_or_unknown"),
        ("app/link.py", "120000 blob", "non_regular_git_tree_entry"),
        ("vendor/submodule", "160000 commit", "non_regular_git_tree_entry"),
    ]:
        tree = allowed + metadata + " " + "c" * 40 + "\t" + relative + "\0"
        monkeypatch.setattr(workflow, "git", lambda root, *args: tree)
        with pytest.raises(workflow.WorkflowError):
            workflow.audit_head_tree(tmp_path, HEAD, manifest)
        report = workflow.read(tmp_path / workflow.OUTPUT / "head-tree-audit.json")
        assert report["status"] == "failed"
        assert {"path": relative, "typecode": expected} in report["findings"]
        assert all(set(finding) == {"path", "typecode"} for finding in report["findings"])
