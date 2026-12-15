"""No live database, provider, container, or application service is used here."""

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import psycopg
import pytest

from scripts import export_project_ledger as ledger

NOW = datetime(2026, 10, 31, 1, 2, 3, tzinfo=UTC)
DSN = "postgresql+psycopg://docmind:secret-not-for-output@127.0.0.1:15432/docmind"
IDENTITY = {"host": "127.0.0.1", "port": 15432, "database": "docmind"}
PROOF = {"transaction_read_only": "on", "transaction_isolation": "repeatable read"}


def row(number=1, **changes):
    result = {
        "id": UUID(int=number), "job_id": UUID(int=999), "budget_month": "2026-10",
        "model": "qwen-plus", "operation": "generation", "status": "succeeded",
        "amount_micro_cny": 11, "reserved_tokens": 100, "reported_tokens": 7,
        "profile_sha256": "a" * 64, "created_at": NOW,
    }
    result.update(changes)
    result["_canonical_row"] = json.dumps(
        {**result, "details": {"request": "private-prompt", "key": "private-api-key"}},
        default=str, sort_keys=True,
    )
    return result


def snapshot(rows):
    return ledger.build_snapshot(
        rows, as_of=NOW, source_identity=IDENTITY, transaction_proof=PROOF,
    )


def test_disjoint_groups_preserve_status_month_model_operation_and_null_vs_zero():
    rows = [
        row(1, reported_tokens=None, status="uncertain", amount_micro_cny=4096),
        row(2, reported_tokens=0, status="uncertain", amount_micro_cny=20),
        row(3, status="reserved", reported_tokens=None),
        row(4), row(5, budget_month="2026-09"), row(6, model="other-model"),
        row(7, operation="rewrite"),
    ]
    result = snapshot(rows)
    assert result["schema_version"] == 1
    assert result["as_of"] == "2026-10-31T01:02:03Z"
    assert result["source"]["row_count"] == 7
    assert len(result["summary_groups"]) == 6
    assert sum(group["count"] for group in result["summary_groups"]) == 7
    uncertain = next(group for group in result["summary_groups"] if group["status"] == "uncertain")
    assert uncertain == {
        "budget_month": "2026-10", "model": "qwen-plus", "operation": "generation",
        "status": "uncertain", "count": 2, "amount_micro_cny": 4116,
        "reserved_tokens_sum": 200, "reported_tokens_known_sum": 0,
        "reported_tokens_unknown_count": 1,
    }
    assert result["rows"][0]["reported_tokens"] is None
    assert result["rows"][1]["reported_tokens"] == 0
    assert "total_spend" not in result
    serialized = json.dumps(result)
    assert "private-prompt" not in serialized and "private-api-key" not in serialized
    assert all("details" not in item and "_canonical_row" not in item for item in result["rows"])
    assert result["accounting_semantics"]["supplier_actual_charges"].startswith("not_available")


def test_full_row_fingerprint_covers_details_and_is_order_independent():
    first, second = row(1), row(2)
    before = snapshot([first, second])
    reordered = snapshot([second, first])
    assert reordered["ledger_fingerprint_sha256"] == before["ledger_fingerprint_sha256"]
    raw = json.loads(first["_canonical_row"])
    raw["details"]["request"] = "changed-private-prompt"
    first["_canonical_row"] = json.dumps(raw, sort_keys=True)
    after = snapshot([first, second])
    assert before["ledger_fingerprint_sha256"] != after["ledger_fingerprint_sha256"]
    assert before["rows"][1] == after["rows"][1]


@pytest.mark.parametrize(("changes", "code"), [
    ({"amount_micro_cny": -1}, "ledger_invalid_amount"),
    ({"amount_micro_cny": True}, "ledger_invalid_amount"),
    ({"reserved_tokens": False}, "ledger_invalid_tokens"),
    ({"reported_tokens": True}, "ledger_invalid_tokens"),
    ({"reported_tokens": -1}, "ledger_invalid_tokens"),
    ({"status": "settled"}, "ledger_unknown_status"),
])
def test_invalid_money_tokens_and_unknown_states_fail_closed(changes, code):
    with pytest.raises(ledger.LedgerExportError, match=f"^{code}$"):
        snapshot([row(**changes)])


def test_duplicate_id_is_rejected_instead_of_summing_across_lessons():
    with pytest.raises(ledger.LedgerExportError, match="^ledger_duplicate_id$"):
        snapshot([row(1), row(1, status="reserved")])


@pytest.mark.parametrize("dsn", [
    DSN.replace("127.0.0.1", "example.com"),
    DSN + "?hostaddr=203.0.113.1", DSN + "?service=external",
    DSN.replace(":15432", ""), DSN.replace("/docmind", "/release_lab"),
    "postgresql:///docmind", DSN.replace("postgresql+psycopg", "sqlite"),
])
def test_only_explicit_local_main_postgresql_is_accepted(dsn):
    with pytest.raises(ledger.LedgerExportError, match="^ledger_local_main_database_required$"):
        ledger.local_connection_parameters(dsn)


class FakeConnection:
    def __init__(self, *, proof=None):
        self.proof = PROOF if proof is None else proof
        self.sql = []
        self.transaction_active = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    @contextmanager
    def transaction(self):
        assert self.isolation_level is psycopg.IsolationLevel.REPEATABLE_READ
        assert self.read_only is True
        assert not self.transaction_active
        self.transaction_active = True
        yield
        self.transaction_active = False

    def execute(self, statement):
        assert self.transaction_active
        self.sql.append(statement)
        if statement.startswith("SHOW "):
            setting = statement.removeprefix("SHOW ")
            return SimpleNamespace(fetchone=lambda: {setting: self.proof[setting]})
        if "transaction_timestamp()" in statement:
            return SimpleNamespace(fetchone=lambda: {"as_of": NOW, "database": "docmind"})
        assert "FROM public.model_calls AS m ORDER BY m.id" in statement
        assert "row_to_json(m)::jsonb::text" in statement
        return SimpleNamespace(fetchall=lambda: [row()])


def test_readonly_connection_proof_and_single_transaction(monkeypatch):
    monkeypatch.setenv("PGHOSTADDR", "203.0.113.1")
    connection = FakeConnection()
    captured = {}

    def connect(**kwargs):
        captured.update(kwargs)
        return connection

    result = ledger.read_snapshot(DSN, connect=connect)
    assert captured["hostaddr"] == captured["host"] == "127.0.0.1"
    assert captured["dbname"] == "docmind" and captured["connect_timeout"] == 3
    assert captured["autocommit"] is False
    assert "default_transaction_read_only=on" in captured["options"]
    assert "timezone=UTC" in captured["options"] and "datestyle=ISO,YMD" in captured["options"]
    assert result["transaction_proof"] == PROOF
    assert len(connection.sql) == 4
    assert all(statement.startswith(("SHOW ", "SELECT ")) for statement in connection.sql)
    assert sum("FROM public.model_calls" in statement for statement in connection.sql) == 1


def test_failed_show_proof_never_reads_model_calls():
    connection = FakeConnection(proof={**PROOF, "transaction_read_only": "off"})
    with pytest.raises(ledger.LedgerExportError, match="^ledger_transaction_proof_failed$"):
        ledger.read_snapshot(DSN, connect=lambda **_: connection)
    assert not any("model_calls" in statement for statement in connection.sql)


def test_database_errors_and_cli_unknown_arguments_do_not_leak(capsys):
    def fail(**kwargs):
        raise RuntimeError(DSN + " private-prompt private-api-key")

    with pytest.raises(ledger.LedgerExportError) as error:
        ledger.read_snapshot(DSN, connect=fail)
    assert str(error.value) == "ledger_database_read_failed"
    with pytest.raises(SystemExit) as exit_info:
        ledger.main(["--dsn", DSN])
    assert exit_info.value.code == "ledger_invalid_arguments"
    assert capsys.readouterr() == ("", "")


def test_export_new_file_only_from_dotenv_without_environment_override(tmp_path, monkeypatch):
    output_root = tmp_path / "lesson29"
    monkeypatch.setattr(ledger, "OUTPUT_ROOT", output_root)
    monkeypatch.setenv("DOCMIND_DATABASE_URL", "postgresql://external:bad@remote:5432/other")
    env = tmp_path / ".env"
    env.write_text(f"DOCMIND_DATABASE_URL={DSN}\n", encoding="utf-8")
    output = output_root / "ledger-main.json"
    result = ledger.export_snapshot(output, env_path=env, connect=lambda **_: FakeConnection())
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert "secret-not-for-output" not in output.read_text(encoding="utf-8")
    with pytest.raises(ledger.LedgerExportError, match="^ledger_output_exists$"):
        ledger.export_snapshot(
            output, env_path=env, connect=lambda **_: pytest.fail("must not connect"),
        )
    assert json.loads(output.read_text(encoding="utf-8")) == result


def test_output_outside_lesson29_and_parent_traversal_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "OUTPUT_ROOT", tmp_path / "lesson29")
    for path in (tmp_path / "outside.json", tmp_path / "lesson29" / ".." / "outside.json"):
        with pytest.raises(ledger.LedgerExportError):
            ledger.validate_output_path(path)


def test_windows_alternate_stream_is_not_a_new_output_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "OUTPUT_ROOT", tmp_path / "lesson29")
    with pytest.raises(ledger.LedgerExportError, match="^ledger_invalid_output_path$"):
        ledger.validate_output_path(tmp_path / "lesson29" / "existing:stream.json")


def test_malformed_dotenv_emits_no_parser_warning_or_secret(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(ledger, "OUTPUT_ROOT", tmp_path / "lesson29")
    env = tmp_path / ".env"
    env.write_text("DOCMIND_DATABASE_URL='private-secret\n", encoding="utf-8")
    with pytest.raises(ledger.LedgerExportError, match="^ledger_invalid_environment_file$"):
        ledger.export_snapshot(
            tmp_path / "lesson29" / "new.json", env_path=env,
            connect=lambda **_: pytest.fail("must not connect"),
        )
    assert caplog.text == ""


def test_reparse_linked_parent_rejected(tmp_path, monkeypatch):
    base = tmp_path / "lesson29"
    base.mkdir()
    monkeypatch.setattr(ledger, "OUTPUT_ROOT", base)
    original_lstat = Path.lstat

    def fake_lstat(path, *args, **kwargs):
        if path == base:
            return SimpleNamespace(st_mode=0, st_file_attributes=0x400)
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", fake_lstat)
    with pytest.raises(ledger.LedgerExportError, match="^ledger_linked_output_path$"):
        ledger.validate_output_path(base / "new.json")
