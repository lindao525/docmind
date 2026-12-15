"""Finite Node planning contracts over synthetic committed trees; no npm or services."""

import json
import subprocess

import pytest

from scripts.ci_node import CONTRACT_PATH, CONTROLLERS, SELECTORS, TOOLS, build_node_lane
from scripts.ci_plan import (
    BOOTSTRAP_PATH,
    CAPABILITY_PATH,
    MANUAL_PATH,
    NODE_PROTOCOL,
    PlanError,
    build_plan,
    reviewed_node_lane,
    sha,
)


@pytest.fixture
def node_files():
    files = {path: b"// reviewed controller\n" for path in CONTROLLERS}
    nodes = []
    for index, path in enumerate(SELECTORS):
        names = [f"case {index}-{n}" for n in range(8 if index < 2 else 7)]
        files[path] = "".join(f"test('{name}', () => {{}});\n" for name in names).encode()
        nodes.extend({"file": path, "name_sha256": sha(name.encode())} for name in names)
    files["frontend/package.json"] = b'{"name":"synthetic"}'
    files["frontend/package-lock.json"] = b'{"lockfileVersion":3}'
    files["frontend/vite.config.ts"] = b"export default {};\n"
    files["frontend/src/App.tsx"] = b"export const App = () => null;\n"
    files[CONTRACT_PATH] = json.dumps(
        {
            "protocol_version": NODE_PROTOCOL,
            "toolchain": TOOLS,
            "selectors": SELECTORS,
            "max_tests": 23,
            "review_note": "Synthetic fixed literal cases, no external clients.",
            "expected_nodes": nodes,
            "test_files_sha256": {path: sha(files[path]) for path in SELECTORS},
        }
    ).encode()
    files[CAPABILITY_PATH] = b'{"files":{},"nodes":{}}'
    return files


def node_review():
    return {
        "protocol_version": NODE_PROTOCOL,
        "selectors": SELECTORS,
        "review_note": "Review exact build and 23 literal cases; no inferred TS graph.",
    }


class Tree:
    def __init__(self, root, files):
        self.root = root
        self.git("init", "--quiet")
        self.git("config", "user.name", "Node contract")
        self.git("config", "user.email", "ci@example.invalid")
        self.git("config", "core.autocrlf", "false")
        for path, value in files.items():
            self.write(path, value)

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args]).decode().strip()

    def write(self, path, value):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(value)

    def commit(self):
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "synthetic Node task")
        return self.git("rev-parse", "HEAD")


def test_frontend_change_requires_explicit_review_and_is_not_empty_green(tmp_path, node_files):
    tree = Tree(tmp_path, node_files)
    base = tree.commit()
    tree.write("frontend/src/App.tsx", b"export const App = () => 'changed';\n")
    head = tree.commit()
    plan = build_plan(tmp_path, mode="affected", base=base, head=head)
    assert plan["status"] == "manual_plan_required"
    assert plan["lanes"] == []
    assert (
        "typescript_dependency_scope_requires_finite_review:frontend/src/App.tsx" in plan["reasons"]
    )
    review = {
        key: plan[key] for key in ("base", "head_semantics", "head_tree_sha256", "change_digest")
    }
    review.update(
        mode="affected", selectors=[], review_note="Finite Node source review.", node=node_review()
    )
    tree.write(MANUAL_PATH, json.dumps(review).encode())
    reviewed_head = tree.commit()
    ready = build_plan(
        tmp_path, mode="affected", base=base, head=reviewed_head, required_plan=MANUAL_PATH
    )
    assert ready["status"] == "ready"
    assert [lane["lane"] for lane in ready["lanes"]] == ["node"]
    assert ready["lanes"][0]["max_tests"] == 23
    assert ready["scope_flags"]["audit_required"]
    assert not ready["scope_flags"]["full_suite"]
    tree.write("frontend/package-lock.json", b'{"lockfileVersion":3,"changed":true}')
    changed = tree.commit()
    with pytest.raises(PlanError, match="reviewed_plan_binding_mismatch"):
        build_plan(tmp_path, mode="affected", base=base, head=changed, required_plan=MANUAL_PATH)


def test_bootstrap_requires_explicit_finite_node_contract(tmp_path, node_files):
    tree = Tree(tmp_path, node_files)
    manifest = {"mode": "bootstrap", "review_note": "Finite reviewed bootstrap.", "selectors": []}
    tree.write(BOOTSTRAP_PATH, json.dumps(manifest).encode())
    head = tree.commit()
    blocked = build_plan(tmp_path, mode="bootstrap", head=head)
    assert blocked["status"] == "manual_plan_required"
    assert "frontend_or_node_control_change_requires_reviewed_node_task" in blocked["reasons"]
    manifest["node"] = node_review()
    tree.write(BOOTSTRAP_PATH, json.dumps(manifest).encode())
    ready = build_plan(tmp_path, mode="bootstrap", head=tree.commit())
    assert ready["status"] == "ready"
    assert ready["lanes"][0]["required_capabilities"] == []


@pytest.mark.parametrize(
    "path",
    [
        "frontend/package-lock.json",
        "frontend/vite.config.ts",
        "frontend/src/App.tsx",
        "frontend/scripts/ci-test-reporter.mjs",
        "scripts/ci_node.py",
    ],
)
def test_input_digest_binds_source_lock_reporter_build_and_runner(node_files, path):
    old = build_node_lane(node_files)
    node_files[path] += b"\n// reviewed change\n"
    new = build_node_lane(node_files)
    assert new["inputs_digest"] != old["inputs_digest"]
    assert new["selection_digest"] == old["selection_digest"]


def test_review_rejects_wildcard_unknown_protocol_missing_note_and_extra_fields(node_files):
    for mutation in (
        {"selectors": ["frontend/src/**/*.test.ts"]},
        {"protocol_version": "unknown"},
        {"review_note": ""},
        {"command": ["npm", "test"]},
    ):
        with pytest.raises(PlanError):
            reviewed_node_lane({"node": {**node_review(), **mutation}}, node_files)
    with pytest.raises(PlanError, match="requires_reviewed_node_task"):
        reviewed_node_lane({}, node_files, required=True)


def test_test_source_or_toolchain_change_cannot_expand_contract_silently(node_files):
    original = node_files[SELECTORS[0]]
    node_files[SELECTORS[0]] += b"test('unreviewed', () => {});\n"
    with pytest.raises(ValueError, match="node_test_source_review_changed"):
        build_node_lane(node_files)
    node_files[SELECTORS[0]] = original
    contract = json.loads(node_files[CONTRACT_PATH])
    contract["toolchain"]["node"] = "25.0.0"
    node_files[CONTRACT_PATH] = json.dumps(contract).encode()
    with pytest.raises(ValueError, match="unreviewed_node_task_contract"):
        build_node_lane(node_files)


def test_review_can_select_a_finite_approved_file_subset(node_files):
    review = node_review()
    review["selectors"] = [SELECTORS[0]]
    lane = reviewed_node_lane({"node": review}, node_files, required=True)[0]
    assert lane["selectors"] == [SELECTORS[0]]
    assert lane["max_tests"] == 8
    assert len(lane["expected_nodes"]) == 8
    assert all(row["file"] == SELECTORS[0] for row in lane["expected_nodes"])
    assert lane["build"] is True
    review["selectors"] = list(reversed(SELECTORS[:2]))
    assert reviewed_node_lane({"node": review}, node_files)[0]["selectors"] == SELECTORS[:2]
    for selectors in ([], None, [SELECTORS[0], SELECTORS[0]], ["frontend/src/new.test.ts"]):
        review["selectors"] = selectors
        with pytest.raises(PlanError):
            reviewed_node_lane({"node": review}, node_files, required=True)


def test_document_only_plan_still_requires_repository_audit(tmp_path, node_files):
    tree = Tree(tmp_path, node_files)
    base = tree.commit()
    tree.write("docs/course/28-synthetic.md", b"Synthetic documentation only.\n")
    plan = build_plan(tmp_path, mode="affected", base=base, head=tree.commit())
    assert plan["status"] == "no_tests_required" and plan["lanes"] == []
    assert plan["scope_flags"]["audit_required"] is True
