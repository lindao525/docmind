"""Fail-closed finite pytest receipt and Python socket guard for owned CI runs.

This is an in-process guard, not an operating-system network sandbox. It does
not claim to constrain arbitrary native libraries or child processes.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


def safe_nodeid(nodeid: str) -> str:
    """Keep source/test identity, but never publish parameter values."""
    if "[" not in nodeid:
        return nodeid
    base, parameter = nodeid.split("[", 1)
    return base + "[sha256:" + hashlib.sha256(parameter.encode()).hexdigest()[:16] + "]"


def matches(node: str, selector: str) -> bool:
    return node == selector or node.startswith(selector + "::") or node.startswith(selector + "[")


def failure_location(excinfo, root: Path) -> dict:
    """Inspect code positions only; never format an exception, frame, or local value."""
    exception_type = excinfo.type.__name__
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", exception_type):
        exception_type = "Exception"
    result = {"exception_type": exception_type, "file": None, "line": None}
    current = excinfo.value.__traceback__
    while current is not None:
        try:
            relative = (
                Path(current.tb_frame.f_code.co_filename).resolve().relative_to(root.resolve())
            )
        except (OSError, ValueError):
            current = current.tb_next
            continue
        if (
            relative.parts[0] in {"app", "scripts", "tests", "migrations", "alembic"}
            and relative.suffix == ".py"
            and all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in relative.parts)
        ):
            result.update({"file": relative.as_posix(), "line": current.tb_lineno})
        current = current.tb_next
    return result


def loopback_address(address: object) -> bool:
    if not isinstance(address, tuple) or len(address) < 2:
        return False
    host = str(address[0]).split("%", 1)[0]
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class ReceiptPlugin:
    def __init__(self, contract: dict):
        self.contract = contract
        self.nodes: list[str] = []
        self.outcomes: dict[str, dict[str, str]] = {}
        self.failure_locations: dict[str, dict[str, dict]] = {}
        self.violations: list[str] = []
        self.denied_connections = 0
        self.original_connect = socket.socket.connect
        self.original_connect_ex = socket.socket.connect_ex

    def install_guard(self):
        def connect(sock, address):
            if not loopback_address(address):
                self.denied_connections += 1
                raise OSError("CI network policy denied a non-loopback connection")
            return self.original_connect(sock, address)

        def connect_ex(sock, address):
            if not loopback_address(address):
                self.denied_connections += 1
                raise OSError("CI network policy denied a non-loopback connection")
            return self.original_connect_ex(sock, address)

        socket.socket.connect = connect
        socket.socket.connect_ex = connect_ex

    def pytest_sessionstart(self, session):
        # The snapshot contains no .env; this is a second independent barrier.
        from app.config import Settings

        Settings.model_config["env_file"] = None

    def pytest_collection_modifyitems(self, session, config, items):
        self.nodes = [item.nodeid for item in items]
        if not self.nodes:
            self.violations.append("zero_collection")
        if len(self.nodes) > self.contract["max_tests"]:
            self.violations.append("collection_exceeds_approved_limit")
        for selector in self.contract["selectors"]:
            if not any(matches(node, selector) for node in self.nodes):
                self.violations.append("planned_selector_not_collected")
        if any(
            not any(matches(node, selector) for selector in self.contract["selectors"])
            for node in self.nodes
        ):
            self.violations.append("unplanned_node_collected")
        if self.violations:
            raise pytest.UsageError("CI finite collection contract failed")

    def pytest_collectreport(self, report):
        if report.failed or report.skipped:
            self.violations.append("collection_failed_or_skipped")

    def pytest_runtest_logreport(self, report):
        result = "xfail" if hasattr(report, "wasxfail") else report.outcome
        self.outcomes.setdefault(report.nodeid, {})[report.when] = result

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        outcome = yield
        report = outcome.get_result()
        if call.excinfo is not None and report.failed:
            self.failure_locations.setdefault(item.nodeid, {})[report.when] = failure_location(
                call.excinfo, Path(item.config.rootpath)
            )

    def pytest_sessionfinish(self, session, exitstatus):
        socket.socket.connect = self.original_connect
        socket.socket.connect_ex = self.original_connect_ex
        rows = []
        for node in self.nodes:
            phases = self.outcomes.get(node, {})
            passed = all(phases.get(phase) == "passed" for phase in ("setup", "call", "teardown"))
            rows.append(
                {
                    "nodeid": safe_nodeid(node),
                    "status": "passed" if passed else "failed",
                    "phases": phases,
                    "failure_locations": self.failure_locations.get(node, {}),
                }
            )
        if not rows or any(row["status"] != "passed" for row in rows):
            self.violations.append("planned_nodes_not_all_passed")
        if self.denied_connections:
            self.violations.append("network_policy_denied_connection")
        if int(exitstatus):
            self.violations.append("pytest_nonzero_exit")
        failed = bool(self.violations)
        receipt = {
            "schema_version": "docmind-ci-results-v1",
            "nodes": rows,
            "collected": len(rows),
            "passed": sum(r["status"] == "passed" for r in rows),
            "violations": sorted(set(self.violations)),
            "denied_connections": self.denied_connections,
            "status": "failed" if failed else "passed",
        }
        output = Path(self.contract["result_file"])
        output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        # Do not serialize exception text, captured output, properties or headers.
        suite = ET.Element(
            "testsuite",
            name="docmind-ci",
            tests=str(len(rows)),
            failures=str(sum(r["status"] != "passed" for r in rows)),
        )
        for row in rows:
            case = ET.SubElement(suite, "testcase", name=row["nodeid"])
            if row["status"] != "passed":
                ET.SubElement(case, "failure", message="Required CI node did not pass")
        if self.violations:
            suite.set("errors", "1")
            ET.SubElement(suite, "error", message="CI execution contract failed")
        ET.ElementTree(suite).write(
            self.contract["junit_file"], encoding="utf-8", xml_declaration=True
        )
        if failed:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_configure(config):
    contract_path = os.environ.get("DOCMIND_CI_CONTRACT")
    if not contract_path:
        raise pytest.UsageError("CI plugin requires a finite execution contract")
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    plugin = ReceiptPlugin(contract)
    plugin.install_guard()
    config.pluginmanager.register(plugin, "docmind-ci-receipt")
