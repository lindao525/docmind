"""Bounded, fail-closed CI selection. This module never imports application/test code.

Reviewed plans bind the resolved base commit and the entire head content tree, excluding
only deploy/ci/required-plan.json. Commit a reviewed plan last: changing any other byte
invalidates it. Bootstrap is explicit and uses a separate, finite reviewed manifest.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path, PurePosixPath

SCHEMA = "docmind-ci-plan-v1"
MANUAL_PATH = "deploy/ci/required-plan.json"
CAPABILITY_PATH = "deploy/ci/test-capabilities.json"
BOOTSTRAP_PATH = "deploy/ci/bootstrap-plan.json"
MAX_FILES = 12
MAX_SELECTORS = 24
LANES = {
    "unit": [],
    "postgres": ["postgres"],
    "storage": ["postgres", "s3"],
    "retrieval": ["postgres", "s3", "qdrant", "opensearch"],
    "control": ["postgres", "s3", "qdrant", "opensearch", "redis_control", "redis_cache"],
    "oidc": ["postgres", "s3", "qdrant", "opensearch", "redis_control", "redis_cache", "oidc"],
}
SHARED = {
    "app/config.py",
    "app/database.py",
    "app/main.py",
    "pyproject.toml",
    "uv.lock",
    "alembic.ini",
    "compose.yaml",
    "AGENTS.md",
    ".gitattributes",
    ".gitignore",
    "scripts/ci_plan.py",
    "scripts/ci_run.py",
    "scripts/ci_pytest.py",
    "scripts/ci_workflow.py",
    "scripts/ci_environment.py",
    "scripts/ci_node.py",
    "scripts/audit_repository.py",
    CAPABILITY_PATH,
    BOOTSTRAP_PATH,
}
NODE_PROTOCOL = "docmind-ci-node-lane-v1"
NODE_SHARED = {
    "scripts/ci_plan.py",
    "scripts/ci_workflow.py",
    "scripts/ci_node.py",
    "scripts/ci_run.py",
    "scripts/audit_repository.py",
    CAPABILITY_PATH,
    BOOTSTRAP_PATH,
    "deploy/ci/node-task-contract.json",
    ".github/workflows/ci.yml",
}


class PlanError(ValueError):
    """A plan cannot safely be executed."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(content):
    return hashlib.sha256(content).hexdigest()


def git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)
    if result.returncode:
        raise PlanError("git_operation_failed:" + args[0])
    return result.stdout


def resolve(root, revision):
    if not revision or revision.startswith("-"):
        raise PlanError("explicit_git_revision_required")
    return git(root, "rev-parse", "--verify", revision + "^{commit}").decode().strip()


def snapshot(root, revision):
    """Read committed blobs in a single batch, never trust a dirty working tree."""
    records = git(root, "ls-tree", "-rz", "--full-tree", revision).split(b"\0")
    entries = []
    for record in records:
        if not record:
            continue
        metadata, path = record.split(b"\t", 1)
        mode, kind, oid = metadata.split()
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise PlanError("unsupported_tree_entry:" + path.decode())
        entries.append((path.decode(), oid))
    process = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch"],
        input=b"".join(oid + b"\n" for _, oid in entries),
        capture_output=True,
        check=True,
    )
    cursor, files = 0, {}
    for path, _ in entries:
        end = process.stdout.index(b"\n", cursor)
        size = int(process.stdout[cursor:end].split()[2])
        files[path] = process.stdout[end + 1 : end + 1 + size]
        cursor = end + size + 2
    return files


def changed_entries(root, base, head):
    parts = git(root, "diff", "--name-status", "-z", "--find-renames", base, head).split(b"\0")
    entries, index = [], 0
    while index < len(parts) and parts[index]:
        status = parts[index].decode()
        index += 1
        old = parts[index].decode()
        index += 1
        new = old
        if status[0] in "RC":
            new = parts[index].decode()
            index += 1
        if old == MANUAL_PATH and new == MANUAL_PATH:
            continue
        entries.append({"status": status, "old_path": old, "path": new})
    return entries


def module_name(path):
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def dependency_graph(files):
    sources = {
        p: b
        for p, b in files.items()
        if p.endswith(".py") and p.split("/")[0] in {"app", "scripts", "tests"}
    }
    modules = {module_name(p): p for p in sources}
    modules.update({PurePosixPath(p).stem: p for p in sources if p.startswith("tests/")})
    graph, uncertain = {}, {}
    for path, content in sources.items():
        dependencies, problems = set(), []
        try:
            tree = ast.parse(content, filename=path)
        except (SyntaxError, ValueError):
            graph[path], uncertain[path] = set(), ["unparseable_python:" + path]
            continue
        package = module_name(path).split(".")
        if not path.endswith("/__init__.py"):
            package.pop()
        for node in ast.walk(tree):
            names = []
            required_module = None
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
                for name in names:
                    if name.startswith(("app.", "scripts.", "tests.", "test_")) and not (
                        name in modules or any(m.startswith(name + ".") for m in modules)
                    ):
                        problems.append("unresolved_internal_import:" + path + ":" + name)
            elif isinstance(node, ast.ImportFrom):
                prefix = node.module or ""
                if node.level:
                    prefix = ".".join(
                        package[: len(package) - node.level + 1] + ([prefix] if prefix else [])
                    )
                names = [prefix] + [prefix + "." + a.name for a in node.names]
                required_module = prefix
                if any(a.name == "*" for a in node.names):
                    problems.append("wildcard_import:" + path)
            elif isinstance(node, ast.Call):
                function = node.func
                call = (
                    function.id
                    if isinstance(function, ast.Name)
                    else (function.attr if isinstance(function, ast.Attribute) else "")
                )
                if call in {
                    "__import__",
                    "import_module",
                    "spec_from_file_location",
                    "exec",
                    "eval",
                }:
                    problems.append("dynamic_code_or_import:" + path)
            if required_module and required_module.startswith(("app", "scripts", "tests", "test_")):
                if required_module not in modules and not any(
                    m.startswith(required_module + ".") for m in modules
                ):
                    problems.append("unresolved_internal_import:" + path + ":" + required_module)
            for name in names:
                bits = name.split(".")
                for length in range(1, len(bits) + 1):
                    target = modules.get(".".join(bits[:length]))
                    if target and target != path:
                        dependencies.add(target)
                if name.startswith(("app.", "scripts.", "tests.", "test_")) and not any(
                    ".".join(bits[:n]) in modules for n in range(1, len(bits) + 1)
                ):
                    problems.append("unresolved_internal_import:" + path + ":" + name)
        graph[path] = dependencies
        uncertain[path] = sorted(set(problems))
    return graph, uncertain


def closure(graph, paths):
    found, pending = set(paths), list(paths)
    while pending:
        for item in graph.get(pending.pop(), ()):
            if item not in found:
                found.add(item)
                pending.append(item)
    return found


def reverse_affected(graph, changed):
    reverse = defaultdict(set)
    for path, dependencies in graph.items():
        for dependency in dependencies:
            reverse[dependency].add(path)
    return closure(reverse, changed)


def is_test(path):
    value = PurePosixPath(path)
    return (
        len(value.parts) == 2
        and value.parts[0] == "tests"
        and value.name.startswith("test_")
        and value.suffix == ".py"
    )


def docs_only(path):
    return path == "README.md" or (
        path.startswith("docs/") and PurePosixPath(path).suffix.lower() in {".md", ".rst", ".txt"}
    )


def load_json(files, path):
    try:
        return json.loads(files[path])
    except (KeyError, ValueError, TypeError) as error:
        raise PlanError("missing_or_invalid_manifest:" + path) from error


def validate_selectors(selectors, files, known_nodes=None):
    if not isinstance(selectors, list) or not selectors or len(selectors) > MAX_SELECTORS:
        raise PlanError("selectors_must_be_nonempty_bounded_list")
    if len(set(selectors)) != len(selectors):
        raise PlanError("duplicate_selector")
    paths = set()
    for selector in selectors:
        if not isinstance(selector, str) or any(c in selector for c in "*?\\"):
            raise PlanError("invalid_selector")
        parts = selector.split("::")
        path = parts[0]
        if not is_test(path) or path not in files or len(parts) > 3:
            raise PlanError("unknown_test_selector:" + selector)
        if "[" in selector or "]" in selector:
            entry = (known_nodes or {}).get(selector, {})
            if not (
                selector.endswith("]")
                and selector.count("[") == selector.count("]") == 1
                and entry.get("sha256") == sha(files[path])
                and entry.get("review_note")
            ):
                raise PlanError("parametrized_node_requires_exact_review:" + selector)
            parts[-1] = parts[-1].split("[", 1)[0]
        tree = ast.parse(files[path], filename=path)
        children = tree.body
        for name in parts[1:]:
            found = next(
                (
                    n
                    for n in children
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and n.name == name
                ),
                None,
            )
            if found is None or (isinstance(found, ast.ClassDef) and not name.startswith("Test")):
                raise PlanError("unknown_test_node:" + selector)
            children = getattr(found, "body", [])
        if len(parts) > 1 and not parts[-1].startswith("test_"):
            raise PlanError("selector_must_identify_test_function:" + selector)
        paths.add(path)
    if len(paths) > MAX_FILES:
        raise PlanError("selected_files_exceed_limit")
    return sorted(selectors)


def capability_lanes(selectors, files, manifest, graph):
    groups = defaultdict(list)
    group_capabilities = defaultdict(set)
    entries = manifest.get("files", {})
    overrides = manifest.get("nodes", {})
    for selector in selectors:
        path = selector.split("::")[0]
        capabilities = set()
        # Imported test fixtures/functions may require more services than the selected file.
        dependencies = {p for p in closure(graph, {path}) if is_test(p)}
        for dependency in dependencies:
            entry = overrides.get(selector) if dependency == path and "::" in selector else None
            entry = entry or entries.get(dependency)
            if not entry or not entry.get("review_note"):
                raise PlanError("unreviewed_test_capabilities:" + dependency)
            if not isinstance(entry.get("capabilities"), list) or not all(
                isinstance(c, str) for c in entry["capabilities"]
            ):
                raise PlanError("invalid_reviewed_capabilities:" + dependency)
            if entry.get("sha256") != sha(files[dependency]):
                raise PlanError("capability_review_hash_changed:" + dependency)
            capabilities.update(entry.get("capabilities", []))
        lane = next(
            (name for name, supported in LANES.items() if capabilities <= set(supported)), None
        )
        if lane is None:
            raise PlanError("unsupported_test_capabilities:" + selector)
        groups[lane].append(selector)
        group_capabilities[lane].update(capabilities)
    hashes = {p: sha(b) for p, b in sorted(files.items()) if p != MANUAL_PATH}
    return [
        {
            "lane": lane,
            "selectors": nodes,
            "required_capabilities": sorted(group_capabilities[lane]),
            "expected_files_sha256": hashes,
            "max_tests": 256,
            "command": ["uv", "run", "--locked", "python", "-m", "pytest", "-q", *nodes],
        }
        for lane, nodes in groups.items()
    ]


def seal(plan):
    plan["plan_digest"] = digest(plan)
    return plan


def reviewed_node_lane(reviewed, files, *, required=False):
    """Review selects a versioned finite task; no TypeScript dependency graph is inferred."""
    selection = reviewed.get("node")
    if selection is None:
        if required:
            raise PlanError("frontend_or_node_control_change_requires_reviewed_node_task")
        return []
    if not isinstance(selection, dict) or set(selection) != {
        "protocol_version",
        "selectors",
        "review_note",
    }:
        raise PlanError("explicit_finite_node_review_required")
    if selection.get("protocol_version") != NODE_PROTOCOL or not selection.get("review_note"):
        raise PlanError("invalid_node_protocol_or_review")
    selectors = selection.get("selectors")
    if (
        not isinstance(selectors, list)
        or not 1 <= len(selectors) <= MAX_FILES
        or not all(isinstance(selector, str) for selector in selectors)
    ):
        raise PlanError("explicit_nonempty_finite_node_selectors_required")
    from scripts.ci_node import build_node_lane

    try:
        lane = build_node_lane(files, selectors=selectors)
    except ValueError as error:
        raise PlanError(str(error)) from error
    if sorted(selectors) != sorted(lane["selectors"]):
        raise PlanError("node_selection_does_not_match_reviewed_task_contract")
    return [lane]


def build_plan(root, *, mode, head, base=None, required_plan=None, bootstrap_plan=BOOTSTRAP_PATH):
    head = resolve(root, head)
    head_files = snapshot(root, head)
    base = resolve(root, base) if base else None
    if mode not in {"affected", "bootstrap"} or (mode == "affected" and not base):
        raise PlanError("affected_requires_base_bootstrap_requires_explicit_mode")
    entries = changed_entries(root, base, head) if base else []
    base_files = snapshot(root, base) if base else {}
    content_changes = [
        {
            **entry,
            "old_sha256": sha(base_files[entry["old_path"]])
            if entry["old_path"] in base_files
            else None,
            "sha256": sha(head_files[entry["path"]]) if entry["path"] in head_files else None,
        }
        for entry in entries
    ]
    tree_hash = digest({p: sha(b) for p, b in sorted(head_files.items()) if p != MANUAL_PATH})
    change_hash = digest({"base": base, "changes": content_changes})
    changed = sorted({p for e in entries for p in (e["old_path"], e["path"])})
    plan = {
        "schema_version": SCHEMA,
        "mode": mode,
        "status": "manual_plan_required",
        "base": base,
        "head": head,
        "head_semantics": "content-tree-excluding-required-plan-v1",
        "head_tree_sha256": tree_hash,
        "change_digest": change_hash,
        "digest_excluded_paths": [MANUAL_PATH],
        "changed_paths": changed,
        "changed_entries": content_changes,
        "candidates": [],
        "reasons": [],
        "lanes": [],
        "scope_flags": {
            "bounded": True,
            "full_suite": False,
            "audit_required": True,
            "paid_verification_allowed": False,
            "historical_tests_executed": False,
        },
    }
    graph, uncertainty = dependency_graph(head_files)
    old_graph, old_uncertainty = dependency_graph(base_files)
    impacted = reverse_affected(graph, set(changed)) | reverse_affected(old_graph, set(changed))
    candidates = sorted(p for p in impacted if is_test(p) and p in head_files)
    plan["candidates"] = candidates
    reasons = []
    reviewed_capabilities = {}
    reviewed = {}
    if mode == "bootstrap":
        reviewed = load_json(head_files, bootstrap_plan)
        if reviewed.get("mode") != "bootstrap" or not reviewed.get("review_note"):
            raise PlanError("invalid_bootstrap_manifest")
        selectors = reviewed.get("selectors")
        reviewed_capabilities = reviewed.get("reviewed_capabilities", {})
        plan["scope_flags"]["bootstrap_representative_only"] = True
    elif required_plan:
        if required_plan != MANUAL_PATH:
            raise PlanError("required_plan_must_use_fixed_excluded_path")
        reviewed = load_json(head_files, required_plan)
        for field in ("base", "head_semantics", "head_tree_sha256", "change_digest"):
            if reviewed.get(field) != plan[field]:
                raise PlanError("reviewed_plan_binding_mismatch:" + field)
        if not reviewed.get("review_note") or reviewed.get("mode") != "affected":
            raise PlanError("reviewed_plan_requires_rationale_and_affected_mode")
        selectors = reviewed.get("selectors")
        reviewed_capabilities = reviewed.get("reviewed_capabilities", {})
        plan["scope_flags"]["reviewed_override"] = True
    else:
        if changed and all(docs_only(p) for p in changed):
            plan["status"] = "no_tests_required"
            plan["reasons"] = ["explicit_documentation_allowlist"]
            return seal(plan)
        for path in changed:
            if (
                path in SHARED
                or path.endswith("/conftest.py")
                or path.startswith(("migrations/", ".github/", "deploy/"))
            ):
                reasons.append("shared_core_or_configuration:" + path)
            elif path.startswith("frontend/"):
                reasons.append("typescript_dependency_scope_requires_finite_review:" + path)
            elif not docs_only(path) and path not in graph and path not in old_graph:
                reasons.append("unclassified_changed_path:" + path)
        relevant = closure(graph, impacted) | closure(old_graph, impacted)
        for path in relevant:
            reasons.extend(uncertainty.get(path, []))
            reasons.extend(old_uncertainty.get(path, []))
        if not candidates:
            reasons.append("no_proven_test_coverage")
        if len(candidates) > MAX_FILES:
            reasons.append("affected_candidates_exceed_limit")
        if reasons:
            plan["reasons"] = sorted(set(reasons))
            return seal(plan)
        selectors = candidates
    try:
        manifest = load_json(head_files, CAPABILITY_PATH)
        for section in ("files", "nodes"):
            manifest.setdefault(section, {}).update(reviewed_capabilities.get(section, {}))
        node_required = any(p.startswith("frontend/") for p in head_files) and any(
            p.startswith("frontend/") or p in NODE_SHARED for p in changed
        )
        if mode == "bootstrap":
            node_required = any(p.startswith("frontend/") for p in head_files)
        node_lanes = reviewed_node_lane(reviewed, head_files, required=node_required)
        if selectors == [] and node_lanes:
            python_lanes = []
        else:
            selectors = validate_selectors(selectors, head_files, manifest.get("nodes"))
            python_lanes = capability_lanes(selectors, head_files, manifest, graph)
        plan["lanes"] = python_lanes + node_lanes
    except (ValueError, SyntaxError) as error:
        plan["reasons"] = [str(error)]
        return seal(plan)
    plan["status"] = "ready"
    return seal(plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mode", choices=["affected", "bootstrap"], required=True)
    parser.add_argument("--base")
    parser.add_argument("--head", required=True)
    parser.add_argument("--required-plan")
    parser.add_argument("--bootstrap-plan", default=BOOTSTRAP_PATH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plan = build_plan(
            args.root,
            mode=args.mode,
            base=args.base,
            head=args.head,
            required_plan=args.required_plan,
            bootstrap_plan=args.bootstrap_plan,
        )
    except (PlanError, OSError, subprocess.SubprocessError) as error:
        plan = seal(
            {
                "schema_version": SCHEMA,
                "status": "manual_plan_required",
                "reasons": [str(error)],
                "lanes": [],
                "scope_flags": {"audit_required": True},
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": plan["status"], "plan_digest": plan["plan_digest"]}))
    return 0 if plan["status"] in {"ready", "no_tests_required"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
