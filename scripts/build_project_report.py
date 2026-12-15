"""Build the lesson-29 evidence report offline, without experiments or model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import tomllib
from collections import defaultdict
from datetime import date
from pathlib import Path

from scripts.render_project_report import render_report
from scripts.report_evidence import EvidenceError, load_evidence, load_manifest
from scripts.report_performance import build_performance
from scripts.report_quality import ReportQualityError, build_quality

ROOT = Path(__file__).resolve().parents[1]
STATUSES = ("succeeded", "uncertain", "reserved")
HISTORY = {
    "cost_l21": "new_model_calls",
    "cost_l22": "new_model_calls",
    "cost_l23": "new_model_calls",
    "cost_l24": "new_model_calls",
    "cost_l25": "new_model_calls",
    "cost_l27": "new_call_rows",
}
TOOLS = (
    "scripts/build_project_report.py",
    "scripts/report_evidence.py",
    "scripts/report_quality.py",
    "scripts/report_performance.py",
    "scripts/render_project_report.py",
    "scripts/export_project_ledger.py",
)


class ProjectReportError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def require(condition, code):
    if not condition:
        raise ProjectReportError(code)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def source(evidence, name, pointer=""):
    return {**evidence[name].reference(), "json_pointer": pointer}


def count(value):
    require(type(value) is int and value >= 0, "REPORT_INVALID_INTEGER")
    return value


def status_groups(rows):
    groups = {
        s: {
            "status": s,
            "count": 0,
            "amount_micro_cny": 0,
            "reserved_tokens_sum": 0,
            "reported_tokens_known_sum": 0,
            "reserved_tokens_known_sum": 0,
            "reserved_tokens_unknown_count": 0,
            "reported_tokens_unknown_count": 0,
        }
        for s in STATUSES
    }
    identifiers = set()
    for row in rows:
        require(
            isinstance(row.get("id"), str) and row["id"] not in identifiers, "REPORT_DUPLICATE_CALL"
        )
        identifiers.add(row["id"])
        require(row.get("status") in groups, "REPORT_UNKNOWN_COST_STATUS")
        group = groups[row["status"]]
        group["count"] += 1
        group["amount_micro_cny"] += count(row["amount_micro_cny"])
        if row.get("reserved_tokens") is None:
            group["reserved_tokens_unknown_count"] += 1
        else:
            group["reserved_tokens_known_sum"] += count(row["reserved_tokens"])
        tokens = row.get("reported_tokens")
        if tokens is None:
            group["reported_tokens_unknown_count"] += 1
        else:
            group["reported_tokens_known_sum"] += count(tokens)
    for group in groups.values():
        group["reserved_tokens_sum"] = (
            None if group["reserved_tokens_unknown_count"] else group["reserved_tokens_known_sum"]
        )
    return list(groups.values())


def build_costs(evidence):
    snapshot = evidence["cost_main_snapshot"].json()
    require(snapshot["schema_version"] == 1, "REPORT_LEDGER_SCHEMA")
    require(
        snapshot["source"]["kind"] == "main_postgresql_model_calls"
        and snapshot["source"]["database"] == "docmind",
        "REPORT_LEDGER_SOURCE",
    )
    require(
        snapshot["transaction_proof"]
        == {
            "transaction_read_only": "on",
            "transaction_isolation": "repeatable read",
        },
        "REPORT_LEDGER_NOT_READ_ONLY",
    )
    rows = snapshot["rows"]
    require(snapshot["source"]["row_count"] == len(rows), "REPORT_LEDGER_COUNT")
    by_status = status_groups(rows)
    expected = defaultdict(
        lambda: {
            "count": 0,
            "amount_micro_cny": 0,
            "reserved_tokens_sum": 0,
            "reported_tokens_known_sum": 0,
            "reported_tokens_unknown_count": 0,
        }
    )
    for row in rows:
        key = tuple(row[k] for k in ("budget_month", "model", "operation", "status"))
        group = expected[key]
        group["count"] += 1
        group["amount_micro_cny"] += row["amount_micro_cny"]
        group["reserved_tokens_sum"] += row["reserved_tokens"]
        if row["reported_tokens"] is None:
            group["reported_tokens_unknown_count"] += 1
        else:
            group["reported_tokens_known_sum"] += row["reported_tokens"]
    actual = {}
    for row in snapshot["summary_groups"]:
        key = tuple(row[k] for k in ("budget_month", "model", "operation", "status"))
        require(key not in actual, "REPORT_LEDGER_GROUP_DUPLICATE")
        actual[key] = {k: row[k] for k in expected.default_factory()}
    require(dict(expected) == actual, "REPORT_LEDGER_AGGREGATE_MISMATCH")
    fingerprint = hashlib.sha256(
        json.dumps(
            [[r["id"], r["row_fingerprint_sha256"]] for r in sorted(rows, key=lambda r: r["id"])],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    require(fingerprint == snapshot["ledger_fingerprint_sha256"], "REPORT_LEDGER_FINGERPRINT")
    unique, occurrences, refs = {}, 0, []
    fields = ("id", "job_id", "model", "operation", "status", "amount_micro_cny", "reported_tokens")
    for key, array_name in HISTORY.items():
        raw = evidence[key].json()
        for row in raw[array_name]:
            occurrences += 1
            item = {field: row[field] for field in fields}
            if item["id"] in unique:
                require(unique[item["id"]] == item, "REPORT_HISTORICAL_CALL_CONFLICT")
            else:
                unique[item["id"]] = item
        refs.append(source(evidence, key, "/" + array_name))
    historical = list(unique.values())
    current = {row["id"]: row for row in rows}
    changed = []
    for row in historical:
        new = current.get(row["id"])
        if new is None or any(new[k] != row[k] for k in fields):
            changed.append(row["id"])
    return {
        "main": {
            "as_of": snapshot["as_of"],
            "row_count": len(rows),
            "by_status": by_status,
            "groups": snapshot["summary_groups"],
            "source": source(evidence, "cost_main_snapshot", "/summary_groups"),
            "ledger_fingerprint_sha256": fingerprint,
        },
        "history_subset": {
            "count": occurrences,
            "unique_count": len(historical),
            "deduplicated_occurrences": occurrences - len(historical),
            "by_status": status_groups(historical),
            "scope": "lessons21-28 selected historical new-call rows, not the full Main ledger",
            "current_snapshot_different_or_missing_rows": len(changed),
            "sources": refs,
        },
        "accounting_notes": [
            "succeeded是应用按可信用量结算的估算，不等于供应商实扣或答案已交付。",
            "uncertain与reserved仍是未决保留；未知tokens保持未知，不按年龄释放或重放。",
            "按唯一调用ID互斥计数；历史新增子集包含在Main中，不能再加到Main总额。",
            "reserved_tokens是保护上界，reported_tokens未知行数与已知总量分别列出。",
            "记录数不是供应商接受请求次数；供应商账单、云资源和完整TCO尚未对账。",
        ],
    }


def build_engineering(evidence):
    fault = evidence["engineering_fault"].json()
    recovery = evidence["engineering_recovery"].json()
    acceptance = evidence["engineering_acceptance"].json()
    require(fault["schema_version"] == "lesson25-fault-execution-summary-v1", "REPORT_FAULT_SCHEMA")
    require(
        recovery["schema_version"] == "docmind-lesson28-verification-v1", "REPORT_RECOVERY_SCHEMA"
    )
    require(
        all(c["status"] == "passed" for c in acceptance["checks"].values())
        and recovery["recovery"]["accepted"],
        "REPORT_RECOVERY_NOT_ACCEPTED",
    )
    business = evidence["engineering_business"].json()
    require(
        business["status"] == "passed" and business["original_uncertain_row_preserved"],
        "REPORT_BUSINESS_STATE",
    )
    versions = {count(row["revision"]): count(row["hours"]) for row in business["answers"]}
    require(
        len(versions) == len(business["answers"]) and set(versions) == {1, 2},
        "REPORT_BUSINESS_VERSIONS",
    )
    return {
        "fault": {
            "scenarios": count(fault["scenarios_passed"]),
            "phases": count(fault["phase_samples"]),
            "sample_files": count(fault["immutable_sample_files"]),
            "original_cleanup_status": fault["original_run_status"],
            "redis_namespace_absence_proven": fault["redis_namespace_absence_proven"],
            "source": source(evidence, "engineering_fault"),
        },
        "business": {
            "measurement_kind": "first_response_sla_working_hours",
            "v1_sla_working_hours": versions[1],
            "v2_sla_working_hours": versions[2],
            "kind": "bounded_native_demo",
            "source": source(evidence, "engineering_business", "/answers"),
            "limitation": "One fictional version-change demo; not a quality or load dataset.",
        },
        "authorization": {
            "scope": "separate_native_role_validation_not_relabeling_old_quality_cases",
            "sources": [source(evidence, "engineering_access", "/scenarios")],
        },
        "recovery": {
            "checks": sorted(acceptance["checks"]),
            "artifact_count": recovery["recovery"]["encrypted_artifacts"],
            "cache_policy": recovery["recovery"]["cache_policy"],
            "source": source(evidence, "engineering_acceptance", "/checks"),
            "sources": [
                source(evidence, "engineering_recovery", "/recovery"),
                source(evidence, "engineering_acceptance", "/checks"),
            ],
        },
        "ci": {
            "node_passed": recovery["node"]["actual_passed"],
            "hosted_validated": False,
            "source": source(evidence, "engineering_recovery", "/node"),
        },
        "boundaries": [
            "故障实验9场景/31阶段/40样本不是正常压测成功率；原清理失败保留。",
            "原故障摘要并未证明Redis命名空间完全消失，不能宣传所有清理均完全证成。",
            "业务双版本演示不是独立泛化评测，合成恢复向量不是Embedding质量证明。",
            "后续原生权限验证单独列证；不将早期质量评测中被阻塞的授权题补记为通过。",
            "本地恢复未建立生产RPO/RTO、高可用、异地KMS或容量SLO。",
            "远程服务器/公开HTTPS暂缓，GitHub托管CI额度未恢复，未重新触发。",
        ],
    }


def _public(value):
    """Drop endpoint identity from shared facts; source hashes/pointers remain intact."""
    if isinstance(value, dict):
        return {
            k: _public(v)
            for k, v in value.items()
            if k not in {"deployment", "base_url", "api_key", "password", "access_token"}
        }
    if isinstance(value, list):
        return [_public(v) for v in value]
    return value


def resolve_pointer(value, pointer):
    require(pointer == "" or pointer.startswith("/"), "REPORT_INVALID_POINTER")
    for part in pointer.split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            require(re.fullmatch(r"0|[1-9][0-9]*", part) is not None, "REPORT_INVALID_POINTER")
            value = value[int(part)]
        else:
            value = value[part]
    return value


def validate_references(facts, evidence):
    checked, parsed = 0, {}

    def walk(value):
        nonlocal checked
        if isinstance(value, dict):
            if {"id", "repo_relative_path", "sha256"} <= value.keys() and (
                "json_pointer" in value or "line_number" in value
            ):
                item = evidence[value["id"]]
                require(
                    value["sha256"] == item.sha256
                    and value["repo_relative_path"] == item.spec.repo_relative_path,
                    "REPORT_REFERENCE_MISMATCH",
                )
                if "json_pointer" in value:
                    if item.spec.id not in parsed:
                        parsed[item.spec.id] = item.json()
                    try:
                        resolve_pointer(parsed[item.spec.id], value["json_pointer"])
                    except (KeyError, IndexError, TypeError):
                        raise ProjectReportError("REPORT_POINTER_MISSING") from None
                    checked += 1
                else:
                    line = value["line_number"]
                    require(
                        type(line) is int
                        and 1 <= line <= len(item.raw_bytes.decode("utf-8-sig").splitlines()),
                        "REPORT_LINE_MISSING",
                    )
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(facts)
    return checked


def make_facts(root, evidence, report_as_of):
    require(date.fromisoformat(report_as_of).isoformat() == report_as_of, "REPORT_INVALID_DATE")
    facts = {
        "schema_version": 1,
        "report_as_of": report_as_of,
        "app_version": tomllib.loads(evidence["project_metadata"].raw_bytes.decode("utf-8"))[
            "project"
        ]["version"],
        "quality": build_quality(evidence),
        "performance": build_performance(evidence),
        "costs": build_costs(evidence),
        "engineering": build_engineering(evidence),
        "improvements": [
            {
                "priority": "P0",
                "problem": "生成质量只有早期小样本基线，五个完整回答未通过。",
                "next_step": (
                    "用后续独立编写且不调参的新集做受控复评；不把已暴露holdout重新叫盲测。"
                ),
                "acceptance": (
                    "冻结模型/数据/提示词，包含无答案、范围与多文档；分别报告完整性和引用。"
                ),
                "evidence_ids": ["quality_baseline_report", "quality_strategy_holdout"],
            },
            {
                "priority": "P0",
                "problem": "同键冷请求两窗8次超时，SQL和来源核验放大。",
                "next_step": "先定位缓存共享工作与SQL放大，再做同机同窗口单因素修复对照。",
                "acceptance": "故障/超时仍计分母、线程真实排空；验证授权与费用不重放。",
                "evidence_ids": ["performance_control_run", "performance_diagnostic"],
            },
            {
                "priority": "P1",
                "problem": "缺少生产容量/尾延迟和正式恢复SLO证据。",
                "next_step": "资源目标确认后进行长期稳定、到达率负载和正式备份恢复演练。",
                "acceptance": "明确硬件、成本、负载、p95总体及RPO/RTO目标，独立记录失败。",
                "evidence_ids": ["performance_control_analysis", "engineering_acceptance"],
            },
            {
                "priority": "P1",
                "problem": "账本仍有未决预留，供应商实扣未对账。",
                "next_step": "取得供应商可核对回执后人工核对，保留原调用身份与审计。",
                "acceptance": "不按时间推断结果，不盲重试，不把预留当已花费。",
                "evidence_ids": ["cost_main_snapshot"],
            },
        ],
        "evidence": [item.reference() for _, item in sorted(evidence.items())],
        "generator_sources": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in TOOLS
        },
    }
    facts = _public(facts)
    facts["verified_json_pointer_references"] = validate_references(facts, evidence)
    return facts


def _output_directory(root, output):
    absolute = Path(os.path.abspath(output))
    allowed = (root / "data/lesson29", root / "docs/reports")
    require(any(absolute.is_relative_to(p) for p in allowed), "REPORT_OUTPUT_OUTSIDE_SCOPE")
    require(not any(part == ".." for part in Path(output).parts), "REPORT_UNSAFE_OUTPUT")
    for path in (absolute, *absolute.parents):
        if path.exists() or path.is_symlink():
            info = path.lstat()
            require(
                not (
                    stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024)
                ),
                "REPORT_LINKED_OUTPUT",
            )
        if path == root:
            break
    return absolute


def build_report(root, manifest_path, manifest_sha256, output_dir, report_as_of):
    root = Path(root).absolute()
    specs = load_manifest(root, manifest_path, manifest_sha256)
    evidence = load_evidence(root, specs)
    facts = make_facts(root, evidence, report_as_of)
    facts["manifest_sha256"] = manifest_sha256
    facts["manifest"] = {"repo_relative_path": manifest_path, "sha256": manifest_sha256}
    contents = {
        "质量性能与成本报告.json": canonical(facts),
        "质量性能与成本报告.md": render_report(facts),
    }
    output = _output_directory(root, output_dir)
    names = (*contents, "report-receipt.json")
    require(
        all(not (output / name).exists() and not (output / name).is_symlink() for name in names),
        "REPORT_OUTPUT_EXISTS",
    )
    output.mkdir(parents=True, exist_ok=True)
    _output_directory(root, output)
    receipt = {
        "schema_version": 1,
        "status": "in_progress",
        "report_as_of": report_as_of,
        "manifest": {"path": manifest_path, "sha256": manifest_sha256},
        "inputs": len(evidence),
        "json_pointer_references": facts["verified_json_pointer_references"],
        "files": {},
        "model_requests": 0,
        "experiments_reexecuted": False,
    }
    for name, content in contents.items():
        with (output / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
        data = (output / name).read_bytes()
        receipt["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    receipt["status"] = "passed"
    with (output / "report-receipt.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical(receipt))
    return receipt


class _SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise ProjectReportError("REPORT_INVALID_ARGUMENTS")


def main():
    try:
        parser = _SafeParser(description=__doc__)
        parser.add_argument("--manifest", required=True)
        parser.add_argument("--manifest-sha256", required=True)
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--report-as-of", required=True)
        args = parser.parse_args()
        receipt = build_report(
            ROOT, args.manifest, args.manifest_sha256, args.output_dir, args.report_as_of
        )
    except (ProjectReportError, EvidenceError, ReportQualityError) as error:
        raise SystemExit(error.code) from None
    except (ValueError, OSError, KeyError, TypeError):
        raise SystemExit("REPORT_BUILD_FAILED") from None
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "inputs": receipt["inputs"],
                "json_pointer_references": receipt["json_pointer_references"],
                "model_requests": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
