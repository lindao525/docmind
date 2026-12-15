"""CI selection contracts: small synthetic Git trees, no external service or application import."""

import json
import subprocess

import pytest

from scripts.ci_plan import (
    BOOTSTRAP_PATH,
    CAPABILITY_PATH,
    MANUAL_PATH,
    PlanError,
    build_plan,
    capability_lanes,
    dependency_graph,
    digest,
    sha,
    validate_selectors,
)


class Repository:
    def __init__(self, root):
        self.root = root
        self.run("init", "--quiet")
        self.run("config", "user.name", "CI contract fixture")
        self.run("config", "user.email", "ci@example.invalid")
        self.run("config", "core.autocrlf", "false")

    def run(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args]).decode().strip()

    def write(self, path, content):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")

    def commit(self):
        self.run("add", ".")
        self.run("commit", "--quiet", "-m", "contract fixture")
        return self.run("rev-parse", "HEAD")

    def review(self, paths):
        entries = {
            p: {
                "sha256": sha((self.root / p).read_bytes()),
                "capabilities": [],
                "review_note": "Synthetic test has no external clients.",
            }
            for p in paths
        }
        self.write(CAPABILITY_PATH, json.dumps({"files": entries, "nodes": {}}))


@pytest.fixture
def repository(tmp_path):
    repo = Repository(tmp_path)
    repo.write("app/leaf.py", "VALUE = 1\n")
    repo.write("tests/test_leaf.py", "from app.leaf import VALUE\ndef test_value(): pass\n")
    repo.review(["tests/test_leaf.py"])
    return repo


def test_reverse_dependencies_relative_package_reexport_and_bare_fixture():
    files = {
        "app/pkg/__init__.py": b"from .leaf import value\n",
        "app/pkg/leaf.py": b"value=1\n",
        "tests/test_helper.py": b"from app.pkg import value\ndef test_helper(): pass\n",
        "tests/test_user.py": b"from test_helper import test_helper\n",
    }
    graph, uncertainty = dependency_graph(files)
    assert graph["app/pkg/__init__.py"] == {"app/pkg/leaf.py"}
    assert "app/pkg/__init__.py" in graph["tests/test_helper.py"]
    assert graph["tests/test_user.py"] == {"tests/test_helper.py"}
    assert not any(uncertainty.values())


def test_affected_exact_file_and_digest(repository):
    base = repository.commit()
    repository.write("app/leaf.py", "VALUE = 2\n")
    head = repository.commit()
    plan = build_plan(repository.root, mode="affected", base=base, head=head)
    assert plan["status"] == "ready"
    assert plan["lanes"][0]["selectors"] == ["tests/test_leaf.py"]
    assert plan["lanes"][0]["required_capabilities"] == []
    unsigned = {k: v for k, v in plan.items() if k != "plan_digest"}
    assert plan["plan_digest"] == digest(unsigned)
    assert not plan["scope_flags"]["full_suite"]
    assert not plan["scope_flags"]["historical_tests_executed"]


def test_delete_and_rename_use_base_graph(repository):
    base = repository.commit()
    (repository.root / "app/leaf.py").rename(repository.root / "app/renamed.py")
    head = repository.commit()
    plan = build_plan(repository.root, mode="affected", base=base, head=head)
    assert plan["candidates"] == ["tests/test_leaf.py"]
    assert any(entry["status"].startswith("R") for entry in plan["changed_entries"])
    (repository.root / "app/renamed.py").unlink()
    deleted = repository.commit()
    deletion = build_plan(repository.root, mode="affected", base=head, head=deleted)
    assert deletion["changed_entries"][0]["status"] == "D"
    assert deletion["status"] == "manual_plan_required"


def test_docs_only_keeps_audit_and_explicit_allowlist(repository):
    base = repository.commit()
    repository.write("docs/course/26-example.md", "documentation\n")
    head = repository.commit()
    plan = build_plan(repository.root, mode="affected", base=base, head=head)
    assert plan["status"] == "no_tests_required"
    assert plan["lanes"] == []
    assert plan["scope_flags"]["audit_required"]
    repository.write("docs/execute.py", "print('not a docs-only change')\n")
    new = repository.commit()
    assert (
        build_plan(repository.root, mode="affected", base=head, head=new)["status"]
        == "manual_plan_required"
    )


@pytest.mark.parametrize(
    "path,content",
    [
        ("app/config.py", "VALUE = 2\n"),
        ("tests/conftest.py", "import pytest\n"),
        ("uv.lock", "version = 1\n"),
        ("unknown.py", "VALUE = 2\n"),
        ("app/leaf.py", "import importlib\nVALUE = importlib.import_module('os')\n"),
    ],
)
def test_uncertain_changes_fail_closed(repository, path, content):
    base = repository.commit()
    repository.write(path, content)
    head = repository.commit()
    plan = build_plan(repository.root, mode="affected", base=base, head=head)
    assert plan["status"] == "manual_plan_required"
    assert plan["reasons"]
    assert not plan["lanes"]


@pytest.mark.parametrize("path", ["scripts/ci_plan.py", "scripts/audit_repository.py"])
def test_ci_control_plane_requires_review_even_with_one_proven_candidate(repository, path):
    repository.write(path, "VALUE = 1\n")
    module = path.removesuffix(".py").replace("/", ".")
    repository.write("tests/test_leaf.py", f"from {module} import VALUE\ndef test_value(): pass\n")
    repository.review(["tests/test_leaf.py"])
    base = repository.commit()
    repository.write(path, "VALUE = 2\n")
    plan = build_plan(repository.root, mode="affected", base=base, head=repository.commit())
    assert plan["candidates"] == ["tests/test_leaf.py"]
    assert plan["status"] == "manual_plan_required"
    assert "shared_core_or_configuration:" + path in plan["reasons"]
    assert plan["lanes"] == []


def test_more_than_twelve_files_never_becomes_full_suite(repository):
    for index in range(13):
        repository.write(f"tests/test_extra_{index}.py", "from app.leaf import VALUE\n")
    base = repository.commit()
    repository.write("app/leaf.py", "VALUE = 2\n")
    plan = build_plan(repository.root, mode="affected", base=base, head=repository.commit())
    assert plan["status"] == "manual_plan_required"
    assert "affected_candidates_exceed_limit" in plan["reasons"]
    assert len(plan["candidates"]) == 14


@pytest.mark.parametrize(
    "selector",
    [
        "tests",
        "tests/*.py",
        "scripts/verify_answers.py",
        "tests/test_leaf.py::test_absent",
        "../tests/test_leaf.py",
    ],
)
def test_unknown_nodes_scripts_and_wildcards_are_rejected(selector):
    with pytest.raises(PlanError):
        validate_selectors([selector], {"tests/test_leaf.py": b"def test_value(): pass\n"})


def test_unknown_capabilities_require_explicit_review():
    files = {"tests/test_sample.py": b"def test_sample(): pass\n"}
    with pytest.raises(PlanError, match="unreviewed_test_capabilities"):
        capability_lanes(["tests/test_sample.py"], files, {}, {})


def test_parameter_requires_exact_hash_review_and_unknown_module_is_uncertain():
    files = {"app/__init__.py": b"", "tests/test_sample.py": b"def test_sample(value): pass\n"}
    selector = "tests/test_sample.py::test_sample[current-350]"
    with pytest.raises(PlanError, match="exact_review"):
        validate_selectors([selector], files)
    review = {selector: {"sha256": sha(files["tests/test_sample.py"]), "review_note": "reviewed"}}
    assert validate_selectors([selector], files, review) == [selector]
    files["app/leaf.py"] = b"import app.missing\n"
    _, uncertainty = dependency_graph(files)
    assert any("app.missing" in problem for problem in uncertainty["app/leaf.py"])


def test_capabilities_union_imported_fixture_and_precise_override():
    files = {
        "tests/test_fixture.py": b"def fixture(): pass\n",
        "tests/test_sample.py": b"from test_fixture import fixture\ndef test_sample(): pass\n",
    }

    def entry(p, c):
        return {"sha256": sha(files[p]), "capabilities": c, "review_note": "reviewed"}

    manifest = {
        "files": {
            "tests/test_fixture.py": entry("tests/test_fixture.py", ["postgres"]),
            "tests/test_sample.py": entry("tests/test_sample.py", ["oidc"]),
        },
        "nodes": {"tests/test_sample.py::test_sample": entry("tests/test_sample.py", ["s3"])},
    }
    graph, _ = dependency_graph(files)
    lanes = capability_lanes(["tests/test_sample.py::test_sample"], files, manifest, graph)
    assert lanes[0]["lane"] == "storage"
    assert lanes[0]["required_capabilities"] == ["postgres", "s3"]
    manifest["nodes"]["tests/test_sample.py::test_sample"]["sha256"] = "bad"
    with pytest.raises(PlanError, match="capability_review_hash_changed"):
        capability_lanes(["tests/test_sample.py::test_sample"], files, manifest, graph)


def test_bootstrap_explicit_and_small_instead_of_empty_base_full_diff(repository):
    repository.write(
        BOOTSTRAP_PATH,
        json.dumps(
            {"mode": "bootstrap", "review_note": "reviewed", "selectors": ["tests/test_leaf.py"]}
        ),
    )
    head = repository.commit()
    with pytest.raises(PlanError, match="explicit_mode"):
        build_plan(repository.root, mode="affected", head=head)
    plan = build_plan(repository.root, mode="bootstrap", head=head)
    assert plan["status"] == "ready"
    assert plan["changed_paths"] == []
    assert plan["scope_flags"]["bootstrap_representative_only"]
    assert plan["lanes"][0]["selectors"] == ["tests/test_leaf.py"]


def test_manual_plan_content_binding_no_self_reference_and_stale_rejected(repository):
    base = repository.commit()
    repository.write("app/config.py", "VALUE = 1\n")
    head = repository.commit()
    unresolved = build_plan(repository.root, mode="affected", base=base, head=head)
    reviewed = {
        key: unresolved[key]
        for key in ("base", "head_semantics", "head_tree_sha256", "change_digest")
    }
    reviewed.update(
        mode="affected",
        review_note="Shared config: finite explicit contract test.",
        selectors=["tests/test_leaf.py"],
    )
    repository.write(MANUAL_PATH, json.dumps(reviewed))
    head = repository.commit()
    plan = build_plan(
        repository.root, mode="affected", base=base, head=head, required_plan=MANUAL_PATH
    )
    assert plan["status"] == "ready"
    assert plan["change_digest"] == unresolved["change_digest"]
    repository.write("app/leaf.py", "VALUE = 7\n")
    head = repository.commit()
    with pytest.raises(PlanError, match="binding_mismatch"):
        build_plan(
            repository.root, mode="affected", base=base, head=head, required_plan=MANUAL_PATH
        )


def test_current_changed_test_needs_fresh_capability_review(repository):
    base = repository.commit()
    repository.write("tests/test_leaf.py", "def test_changed(): pass\n")
    plan = build_plan(repository.root, mode="affected", base=base, head=repository.commit())
    assert plan["candidates"] == ["tests/test_leaf.py"]
    assert plan["status"] == "manual_plan_required"
    assert "capability_review_hash_changed" in plan["reasons"][0]


def test_snapshot_reads_commit_not_dirty_worktree(repository):
    base = repository.commit()
    repository.write("app/leaf.py", "VALUE = 2\n")
    head = repository.commit()
    repository.write("tests/test_leaf.py", "raise RuntimeError('dirty code must not be read')\n")
    assert build_plan(repository.root, mode="affected", base=base, head=head)["status"] == "ready"


def test_git_attributes_preserve_raw_crlf_hashes(repository):
    repository.write(".gitattributes", "* -text\n")
    path = repository.root / "tests/test_leaf.py"
    path.write_bytes(b"from app.leaf import VALUE\r\ndef test_value(): pass\r\n")
    repository.review(["tests/test_leaf.py"])
    base = repository.commit()
    repository.write("app/leaf.py", "VALUE = 2\n")
    plan = build_plan(repository.root, mode="affected", base=base, head=repository.commit())
    assert plan["status"] == "ready"
    assert plan["lanes"][0]["expected_files_sha256"]["tests/test_leaf.py"] == sha(path.read_bytes())


def test_reviewed_unknown_test_can_be_enabled_only_for_bound_plan(repository):
    base = repository.commit()
    repository.write("tests/test_new.py", "def test_new(): pass\n")
    head = repository.commit()
    unresolved = build_plan(repository.root, mode="affected", base=base, head=head)
    reviewed = {
        key: unresolved[key]
        for key in ("base", "head_semantics", "head_tree_sha256", "change_digest")
    }
    reviewed.update(
        mode="affected",
        review_note="Review new unit test within this change.",
        selectors=["tests/test_new.py"],
        reviewed_capabilities={
            "files": {
                "tests/test_new.py": {
                    "sha256": sha((repository.root / "tests/test_new.py").read_bytes()),
                    "review_note": "No external clients.",
                    "capabilities": [],
                }
            }
        },
    )
    repository.write(MANUAL_PATH, json.dumps(reviewed))
    plan = build_plan(
        repository.root,
        mode="affected",
        base=base,
        head=repository.commit(),
        required_plan=MANUAL_PATH,
    )
    assert plan["status"] == "ready"
    assert plan["lanes"][0]["selectors"] == ["tests/test_new.py"]
