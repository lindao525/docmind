"""Finite CI execution contracts; synthetic snapshots, no live service or model calls."""

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ci_pytest import ReceiptPlugin, loopback_address
from scripts.ci_run import (
    clean_environment,
    digest_file,
    load_execution_environment,
    load_lane,
    run_lane,
    safe_source,
    validate_selectors,
)


def seal(plan):
    plan["plan_digest"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    return plan


def test_selector_budget_requires_exact_finite_files(tmp_path):
    (tmp_path / "tests").mkdir()
    for index in range(13):
        (tmp_path / f"tests/test_{index}.py").write_text("", encoding="utf-8")
    assert validate_selectors(["tests/test_0.py::test_ok"], tmp_path)
    invalid = [
        ["tests"],
        ["tests/*.py"],
        ["../tests/test_0.py"],
        ["tests/test_0.py"] * 2,
        [f"tests/test_{i}.py" for i in range(13)],
    ]
    for selectors in invalid:
        with pytest.raises(ValueError):
            validate_selectors(selectors, tmp_path)


def test_plan_digest_source_and_test_budget_are_bound(tmp_path):
    path = tmp_path / "tests/test_sample.py"
    path.parent.mkdir()
    path.write_text("def test_ok(): pass\n", encoding="utf-8")
    plan = seal(
        {
            "status": "ready",
            "lanes": [
                {
                    "lane": "unit",
                    "max_tests": 1,
                    "selectors": ["tests/test_sample.py"],
                    "expected_files_sha256": {"tests/test_sample.py": digest_file(path)},
                }
            ],
        }
    )
    assert load_lane(plan, "unit", tmp_path)["max_tests"] == 1
    path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        load_lane(plan, "unit", tmp_path)
    plan["status"] = "manual_plan_required"
    with pytest.raises(ValueError):
        load_lane(plan, "unit", tmp_path)


def test_secret_runtime_paths_are_rejected_without_reading(tmp_path):
    for relative in (".env", "data/a.py", ".venv/a.py", "../escape.py", "secrets/key"):
        with pytest.raises(ValueError):
            safe_source(tmp_path, relative)
    template = tmp_path / ".env.example"
    template.write_text("DOCMIND_MODEL_API_KEY=ci-dummy-key\n", encoding="utf-8")
    assert safe_source(tmp_path, ".env.example") == template


def test_clean_environment_rejects_real_key_and_removes_developer_state():
    with pytest.raises(ValueError, match="credentials"):
        clean_environment({"DOCMIND_MODEL_API_KEY": "real-key-do-not-print"})
    result = clean_environment(
        {
            "PATH": "bin",
            "HTTPS_PROXY": "http://sensitive-proxy",
            "DOCMIND_DATABASE_URL": "developer-dsn",
            "HOME": "private",
        }
    )
    assert "HTTPS_PROXY" not in result and "DOCMIND_DATABASE_URL" not in result
    assert result["AWS_EC2_METADATA_DISABLED"] == "true"
    assert result["DOCMIND_MODEL_API_KEY"] == "ci-dummy-key"


def test_exact_runtime_sentinel_is_allowed_and_only_owned_application_values_enter_child():
    from scripts.ci_environment import MODEL_SENTINEL

    source = {"DOCMIND_MODEL_API_KEY": MODEL_SENTINEL, "DOCMIND_DATABASE_URL": "developer-dsn"}
    assert "DOCMIND_DATABASE_URL" not in clean_environment(source)
    owned = {
        "DOCMIND_MODEL_API_KEY": MODEL_SENTINEL,
        "DOCMIND_DATABASE_URL": "owned-dsn",
        "CI_POSTGRES_PASSWORD": "build-only-password",
    }
    child = clean_environment(source, owned)
    assert child["DOCMIND_MODEL_API_KEY"] == MODEL_SENTINEL
    assert child["DOCMIND_DATABASE_URL"] == "owned-dsn"
    assert "CI_POSTGRES_PASSWORD" not in child
    with pytest.raises(ValueError, match="credentials"):
        clean_environment({"DOCMIND_MODEL_API_KEY": MODEL_SENTINEL + "-extra"})


def test_environment_owner_uses_exact_validated_sibling_and_rejects_other_roots(
    tmp_path, monkeypatch
):
    root = tmp_path / "repository"
    directory = root / "data/lesson26/env-contract"
    directory.mkdir(parents=True)
    owner = directory / "owner.json"
    owner.write_text('{"env_file":"arbitrary-secret.env"}', encoding="utf-8")
    env = directory / "ci.env"
    env.write_text("# validated by runtime loader only\n", encoding="utf-8")
    manifest = {"root": str(root), "env_file": str(env), "data_dir": str(directory)}
    calls = []

    def load_owned(path):
        calls.append(path)
        return manifest, {"DOCMIND_DATABASE_URL": "owned-dsn"}

    monkeypatch.setattr("scripts.ci_environment.load_owned", load_owned)
    assert load_execution_environment(owner, root)[1]["DOCMIND_DATABASE_URL"] == "owned-dsn"
    assert load_execution_environment(env, root)[0] == manifest
    assert calls == [env.resolve(), env.resolve()]
    with pytest.raises(ValueError, match="another source"):
        load_execution_environment(owner, tmp_path / "other-project")
    arbitrary = directory / "other.env"
    arbitrary.write_text("# not accepted\n", encoding="utf-8")
    with pytest.raises(ValueError, match="owner.json"):
        load_execution_environment(arbitrary, root)


def test_loopback_policy_does_not_open_any_connection():
    assert loopback_address(("127.0.0.1", 1))
    assert loopback_address(("::1", 1, 0, 0))
    assert loopback_address(("localhost", 1))
    for address in (
        ("169.254.169.254", 80),
        ("198.51.100.1", 443),
        ("provider.example", 443),
        "/tmp/socket",
    ):
        assert not loopback_address(address)


@pytest.mark.parametrize(
    "mode", ["pass", "skip", "xfail", "deny", "empty", "missing", "timeout", "failure_metadata"]
)
def test_real_child_receipts_fail_closed_and_do_not_read_developer_env(tmp_path, monkeypatch, mode):
    root = tmp_path / "repository"
    root.mkdir()
    # The source-only snapshot, rather than an env parsing override alone, isolates
    # tests and any child process from the developer .env.
    (root / ".env").write_text("MUST_NOT_READ=developer-secret\n", encoding="utf-8")
    plugin = Path(__file__).resolve().parents[1] / "scripts/ci_pytest.py"
    sources = {
        "scripts/__init__.py": "",
        "scripts/ci_pytest.py": plugin.read_text(encoding="utf-8"),
        "app/__init__.py": "",
        "app/config.py": "class Settings:\n    model_config = {'env_file': '.env'}\n",
        "tests/test_sample.py": {
            "pass": (
                "from pathlib import Path\ndef test_ok():\n    assert not Path('.env').exists()\n"
            ),
            "skip": (
                "import pytest\n@pytest.mark.skip(reason='sensitive-key')\ndef test_ok(): pass\n"
            ),
            "xfail": (
                "import pytest\n@pytest.mark.xfail(reason='sensitive-key')\n"
                "def test_ok(): assert False\n"
            ),
            "deny": (
                "import socket\ndef test_ok():\n    try:\n"
                "        socket.socket().connect(('198.51.100.1', 80))\n"
                "    except OSError: pass\n"
            ),
            "empty": "# no test\n",
            "missing": "def test_ok(): pass\n",
            "timeout": "def test_ok(): pass\n",
            "failure_metadata": (
                "import pytest\n@pytest.fixture\ndef broken():\n"
                "    raise RuntimeError('failure-canary-keep-private')\n"
                "def test_ok(broken): pass\n"
            ),
        }[mode],
    }
    entries = []
    for relative, content in sources.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        entries.append(
            {
                "path": relative,
                "sha256": digest_file(path),
                "size_bytes": path.stat().st_size,
                "file_type": "regular",
                "mode": "100644",
                "git_ignored": False,
            }
        )
    manifest = {
        "schema_version": 1,
        "files": entries,
        "total_bytes": sum(entry["size_bytes"] for entry in entries),
    }
    monkeypatch.setattr(
        "scripts.audit_repository.audit_repository",
        lambda _root: ({"status": "ready_for_review"}, manifest),
    )
    for key in ("DOCMIND_MODEL_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    selector = "tests/test_sample.py" + ("::test_missing" if mode == "missing" else "")
    plan = seal(
        {
            "status": "ready",
            "lanes": [
                {
                    "lane": "unit",
                    "max_tests": 1,
                    "selectors": [selector],
                    "required_capabilities": [],
                    "expected_files_sha256": {entry["path"]: entry["sha256"] for entry in entries},
                }
            ],
        }
    )
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    if mode == "timeout":

        def timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired("pytest", 900)

        monkeypatch.setattr("scripts.ci_run.subprocess.run", timeout)
    receipt = run_lane(plan_path, "unit", manifest_path, root / "data/results", root=root)
    assert receipt["status"] == ("passed" if mode == "pass" else "failed")
    encoded = json.dumps(receipt)
    assert "sensitive-key" not in encoded and "developer-secret" not in encoded
    assert receipt["result"].get("denied_connections", 0) == (1 if mode == "deny" else 0)
    if mode == "timeout":
        assert "execution_timeout" in receipt["result"]["violations"]
    assert list((root / "data/results").glob("run-*/junit.xml"))
    if mode == "failure_metadata":
        assert receipt["result"]["nodes"][0]["failure_locations"] == {
            "setup": {"exception_type": "RuntimeError", "file": "tests/test_sample.py", "line": 4}
        }
        assert "failure-canary-keep-private" not in encoded
        for report in (root / "data/results").glob("run-*/junit.xml"):
            assert "failure-canary-keep-private" not in report.read_text(encoding="utf-8")


def test_collection_contract_refuses_missing_selector_and_oversized_count():
    plugin = ReceiptPlugin({"selectors": ["tests/test_x.py::test_missing"], "max_tests": 1})
    with pytest.raises(pytest.UsageError):
        plugin.pytest_collection_modifyitems(
            None,
            None,
            [
                SimpleNamespace(nodeid="tests/test_x.py::test_a"),
                SimpleNamespace(nodeid="tests/test_x.py::test_b"),
            ],
        )
    assert set(plugin.violations) == {
        "planned_selector_not_collected",
        "collection_exceeds_approved_limit",
        "unplanned_node_collected",
    }


def test_integration_lane_fails_before_source_copy_without_owned_runtime(tmp_path):
    test = tmp_path / "tests/test_sample.py"
    test.parent.mkdir()
    test.write_text("", encoding="utf-8")
    plan = seal(
        {
            "status": "ready",
            "lanes": [
                {
                    "lane": "postgres",
                    "max_tests": 1,
                    "selectors": ["tests/test_sample.py"],
                    "required_capabilities": ["postgres"],
                    "expected_files_sha256": {"tests/test_sample.py": digest_file(test)},
                }
            ],
        }
    )
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="owned CI runtime"):
        run_lane(path, "postgres", tmp_path / "not-read.json", tmp_path / "data/out", root=tmp_path)
    assert not (tmp_path / "data").exists()
