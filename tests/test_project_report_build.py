import hashlib
import json

import pytest

from scripts import build_project_report as report
from scripts.report_evidence import EvidenceSpec, VerifiedEvidence


def evidence(name, value):
    raw = json.dumps(value).encode()
    digest = hashlib.sha256(raw).hexdigest()
    return VerifiedEvidence(
        EvidenceSpec(name, f"data/{name}.json", digest, "test"), raw, digest, len(raw)
    )


def test_unknown_tokens_and_unrecorded_reservations_are_not_zero():
    groups = report.status_groups(
        [
            {
                "id": "unknown",
                "status": "uncertain",
                "amount_micro_cny": 9,
                "reported_tokens": None,
            },
            {
                "id": "zero",
                "status": "uncertain",
                "amount_micro_cny": 0,
                "reported_tokens": 0,
                "reserved_tokens": 0,
            },
        ]
    )
    uncertain = next(row for row in groups if row["status"] == "uncertain")
    assert uncertain["count"] == 2
    assert uncertain["reported_tokens_known_sum"] == 0
    assert uncertain["reported_tokens_unknown_count"] == 1
    assert uncertain["reserved_tokens_sum"] is None
    assert uncertain["reserved_tokens_unknown_count"] == 1


@pytest.mark.parametrize(
    "rows,code",
    [
        ([{"id": "x", "status": "uncertain", "amount_micro_cny": 1}] * 2, "REPORT_DUPLICATE_CALL"),
        ([{"id": "x", "status": "failed", "amount_micro_cny": 0}], "REPORT_UNKNOWN_COST_STATUS"),
        ([{"id": "x", "status": "succeeded", "amount_micro_cny": True}], "REPORT_INVALID_INTEGER"),
    ],
)
def test_invalid_cost_population_is_rejected(rows, code):
    with pytest.raises(report.ProjectReportError, match=code):
        report.status_groups(rows)


def cost_evidence():
    row = {
        "id": "a",
        "job_id": "j",
        "model": "m",
        "operation": "embedding",
        "status": "succeeded",
        "amount_micro_cny": 7,
        "reported_tokens": 0,
        "reserved_tokens": 2,
        "budget_month": "2026-10",
        "row_fingerprint_sha256": "1" * 64,
    }
    group = {key: row[key] for key in ("budget_month", "model", "operation", "status")}
    group.update(
        count=1,
        amount_micro_cny=7,
        reserved_tokens_sum=2,
        reported_tokens_known_sum=0,
        reported_tokens_unknown_count=0,
    )
    main = {
        "schema_version": 1,
        "as_of": "2026-10-31T00:00:00+00:00",
        "source": {"kind": "main_postgresql_model_calls", "database": "docmind", "row_count": 1},
        "transaction_proof": {
            "transaction_read_only": "on",
            "transaction_isolation": "repeatable read",
        },
        "summary_groups": [group],
        "rows": [row],
        "ledger_fingerprint_sha256": hashlib.sha256(
            json.dumps([["a", "1" * 64]], separators=(",", ":")).encode()
        ).hexdigest(),
    }
    values = {"cost_main_snapshot": evidence("cost_main_snapshot", main)}
    for index, (key, field) in enumerate(report.HISTORY.items()):
        values[key] = evidence(key, {field: [row] if index < 2 else []})
    return values, main


def test_repeated_history_is_deduplicated_and_not_added_to_main():
    values, _ = cost_evidence()
    facts = report.build_costs(values)
    assert facts["main"]["row_count"] == 1
    assert facts["history_subset"]["count"] == 2
    assert facts["history_subset"]["unique_count"] == 1
    assert facts["history_subset"]["deduplicated_occurrences"] == 1
    assert facts["main"]["by_status"][0]["amount_micro_cny"] == 7
    assert facts["history_subset"]["by_status"][0]["amount_micro_cny"] == 7


def test_trusted_file_hash_does_not_excuse_inconsistent_aggregation():
    values, main = cost_evidence()
    main["summary_groups"][0]["amount_micro_cny"] = 1
    values["cost_main_snapshot"] = evidence("cost_main_snapshot", main)
    with pytest.raises(report.ProjectReportError, match="REPORT_LEDGER_AGGREGATE_MISMATCH"):
        report.build_costs(values)


def test_reference_must_resolve_in_the_exact_pinned_input():
    item = evidence("source", {"a/b": [{"x~y": 9}]})
    ref = {**item.reference(), "json_pointer": "/a~1b/0/x~0y"}
    assert report.validate_references({"metric": ref}, {"source": item}) == 1
    ref["json_pointer"] = "/a~1b/1/x~0y"
    with pytest.raises(report.ProjectReportError, match="REPORT_POINTER_MISSING"):
        report.validate_references(ref, {"source": item})


def test_markdown_sources_require_real_lines_without_fake_json_pointers():
    raw = b"first line\nsecond line\n"
    digest = hashlib.sha256(raw).hexdigest()
    item = VerifiedEvidence(
        EvidenceSpec("note", "data/note.md", digest, "test"), raw, digest, len(raw)
    )
    ref = {**item.reference(), "line_number": 2}
    assert report.validate_references(ref, {"note": item}) == 0
    ref["line_number"] = 3
    with pytest.raises(report.ProjectReportError, match="REPORT_LINE_MISSING"):
        report.validate_references(ref, {"note": item})


def test_deterministic_output_and_no_overwrite(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    source = tmp_path / "data/input.json"
    source.write_text('{"value":1}', encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "evidence": [
            {
                "id": "input",
                "repo_relative_path": "data/input.json",
                "role": "test",
                "expected_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        ],
    }
    manifest_path = tmp_path / "data/manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        report,
        "make_facts",
        lambda *args: {"schema_version": 1, "verified_json_pointer_references": 0},
    )
    monkeypatch.setattr(report, "render_report", lambda facts: "fixed report\n")
    first, second = (tmp_path / "data/lesson29" / name for name in ("a", "b"))
    a = report.build_report(tmp_path, "data/manifest.json", digest, first, "2026-10-31")
    b = report.build_report(tmp_path, "data/manifest.json", digest, second, "2026-10-31")
    assert a["files"] == b["files"]
    with pytest.raises(report.ProjectReportError, match="REPORT_OUTPUT_EXISTS"):
        report.build_report(tmp_path, "data/manifest.json", digest, first, "2026-10-31")
    assert source.read_text(encoding="utf-8") == '{"value":1}'
    with pytest.raises(report.ProjectReportError, match="REPORT_OUTPUT_OUTSIDE_SCOPE"):
        report.build_report(
            tmp_path, "data/manifest.json", digest, tmp_path / "unrelated", "2026-10-31"
        )


def test_invalid_cli_never_echoes_supplied_secret(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["report", "--unknown-token", "private-text-123"])
    with pytest.raises(SystemExit, match="REPORT_INVALID_ARGUMENTS"):
        report.main()
    captured = capsys.readouterr()
    assert "private-text-123" not in captured.out + captured.err
