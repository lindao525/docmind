"""Export the Main model ledger once, using a verified read-only local snapshot.

This is an operator tool, not a billing reconciliation or settlement command.
Credentials come only from the project's .env and never appear in output/errors.
"""

import argparse
import hashlib
import json
import re
import stat
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import psycopg
from dotenv.parser import parse_stream
from psycopg.rows import dict_row
from sqlalchemy.engine import make_url

from app.observability.ledger_exporter import FEE_STATES

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "data" / "lesson29"
FIELDS = (
    "id", "job_id", "budget_month", "model", "operation", "status",
    "amount_micro_cny", "reserved_tokens", "reported_tokens", "profile_sha256", "created_at",
)
FINGERPRINT_METHOD = (
    "sha256 of UTF-8 PostgreSQL row_to_json(row)::jsonb::text with UTC/ISO,YMD; "
    "ledger sha256 of compact ASCII JSON [[id,row_sha256],...] ordered by id; "
    "covers every raw column including details without exporting details"
)
ACCOUNTING_SEMANTICS = {
    "amount_unit": "micro_cny",
    "succeeded": "application estimate from recorded usage; not supplier actual charges",
    "uncertain": "unresolved conservative reservation; not confirmed expenditure",
    "reserved": "potentially unresolved reservation; not confirmed expenditure",
    "reported_tokens_null": "unknown, preserved separately from known zero",
    "count": "unique local ledger rows; not a count of supplier billing events",
    "scope": "all Main ledger rows once; no lesson-level additive reconstruction",
    "supplier_actual_charges": "not_available_from_application_ledger",
}


class LedgerExportError(ValueError):
    """Only fixed, nonsecret error codes may cross the operator boundary."""


def _fail(code: str):
    raise LedgerExportError(code)


def local_connection_parameters(dsn: str) -> tuple[dict, dict]:
    """No DNS, socket, service, URL query overrides, or external endpoint allowed."""
    try:
        url = make_url(dsn)
        valid = (
            url.drivername in {"postgresql", "postgresql+psycopg"}
            and url.host in {"127.0.0.1", "::1"}
            and type(url.port) is int and 1 <= url.port <= 65535
            and url.database == "docmind"
            and bool(url.username) and bool(url.password) and not url.query
        )
        if not valid:
            _fail("ledger_local_main_database_required")
        identity = {"host": url.host, "port": url.port, "database": url.database}
        parameters = {
            "host": url.host, "hostaddr": url.host, "port": url.port, "dbname": url.database,
            "user": url.username, "password": url.password,
            "connect_timeout": 3, "autocommit": False, "row_factory": dict_row,
            "options": (
                "-c default_transaction_read_only=on -c timezone=UTC "
                "-c datestyle=ISO,YMD -c statement_timeout=5000 -c lock_timeout=2000"
            ),
        }
        return parameters, identity
    except LedgerExportError:
        raise
    except Exception:
        raise LedgerExportError("ledger_local_main_database_required") from None


def _integer(value, code: str) -> int:
    if type(value) is not int or value < 0:
        _fail(code)
    return value


def _utc(value) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        _fail("ledger_invalid_timestamp")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _label(value, maximum: int) -> str:
    if (
        not isinstance(value, str) or not value or len(value) > maximum
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        _fail("ledger_invalid_label")
    return value


def build_snapshot(
    rows: Iterable[Mapping], *, as_of: datetime, source_identity: Mapping,
    transaction_proof: Mapping,
) -> dict:
    """Pure aggregation: disjoint groups, strict integers, null != known zero."""
    if dict(transaction_proof) != {
        "transaction_read_only": "on", "transaction_isolation": "repeatable read",
    }:
        _fail("ledger_transaction_proof_failed")
    identity = dict(source_identity)
    if (
        set(identity) != {"host", "port", "database"}
        or identity["host"] not in {"127.0.0.1", "::1"}
        or identity["database"] != "docmind"
        or type(identity["port"]) is not int or not 1 <= identity["port"] <= 65535
    ):
        _fail("ledger_invalid_source_identity")
    groups, clean, identifiers = {}, [], set()
    for row in rows:
        try:
            item = {field: row[field] for field in FIELDS}
            for field in ("id", "job_id"):
                item[field] = str(UUID(str(item[field])))
            if item["id"] in identifiers:
                _fail("ledger_duplicate_id")
            identifiers.add(item["id"])
            if item["status"] not in FEE_STATES:
                _fail("ledger_unknown_status")
            month = item["budget_month"]
            if not isinstance(month, str) or re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month) is None:
                _fail("ledger_invalid_budget_month")
            item["model"] = _label(item["model"], 200)
            item["operation"] = _label(item["operation"], 40)
            profile = item["profile_sha256"]
            if not isinstance(profile, str) or re.fullmatch(r"[0-9a-f]{64}", profile) is None:
                _fail("ledger_invalid_profile")
            amount = _integer(item["amount_micro_cny"], "ledger_invalid_amount")
            reserved = _integer(item["reserved_tokens"], "ledger_invalid_tokens")
            reported = item["reported_tokens"]
            if reported is not None:
                _integer(reported, "ledger_invalid_tokens")
            item["created_at"] = _utc(item["created_at"])
            canonical = row["_canonical_row"]
            if not isinstance(canonical, str) or not canonical:
                _fail("ledger_missing_raw_fingerprint_source")
            item["row_fingerprint_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            key = tuple(item[field] for field in ("budget_month", "model", "operation", "status"))
            group = groups.setdefault(key, {
                **dict(zip(("budget_month", "model", "operation", "status"), key, strict=True)),
                "count": 0, "amount_micro_cny": 0, "reserved_tokens_sum": 0,
                "reported_tokens_known_sum": 0, "reported_tokens_unknown_count": 0,
            })
            group["count"] += 1
            group["amount_micro_cny"] += amount
            group["reserved_tokens_sum"] += reserved
            if reported is None:
                group["reported_tokens_unknown_count"] += 1
            else:
                group["reported_tokens_known_sum"] += reported
            clean.append(item)
        except LedgerExportError:
            raise
        except Exception:
            raise LedgerExportError("ledger_invalid_row") from None
    clean.sort(key=lambda item: item["id"])
    fingerprint_input = json.dumps(
        [[item["id"], item["row_fingerprint_sha256"]] for item in clean],
        ensure_ascii=True, separators=(",", ":"),
    ).encode("ascii")
    return {
        "schema_version": 1, "as_of": _utc(as_of),
        "source": {
            "kind": "main_postgresql_model_calls", **identity,
            "table": "public.model_calls", "row_count": len(clean),
        },
        "transaction_proof": dict(transaction_proof),
        "summary_groups": [groups[key] for key in sorted(groups)], "rows": clean,
        "ledger_fingerprint_sha256": hashlib.sha256(fingerprint_input).hexdigest(),
        "fingerprint_method": FINGERPRINT_METHOD,
        "accounting_semantics": dict(ACCOUNTING_SEMANTICS),
    }


def read_snapshot(dsn: str, *, connect: Callable | None = None) -> dict:
    parameters, identity = local_connection_parameters(dsn)
    try:
        with (connect or psycopg.connect)(**parameters) as connection:
            connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            connection.read_only = True
            with connection.transaction():
                proof = {
                    setting: connection.execute(f"SHOW {setting}").fetchone()[setting]
                    for setting in ("transaction_read_only", "transaction_isolation")
                }
                if proof != {
                    "transaction_read_only": "on", "transaction_isolation": "repeatable read",
                }:
                    _fail("ledger_transaction_proof_failed")
                metadata = connection.execute(
                    "SELECT transaction_timestamp() AS as_of, current_database() AS database"
                ).fetchone()
                if metadata["database"] != identity["database"]:
                    _fail("ledger_database_identity_mismatch")
                rows = connection.execute(
                    "SELECT m.id, m.job_id, m.budget_month, m.model, m.operation, m.status, "
                    "m.amount_micro_cny, m.reserved_tokens, m.reported_tokens, "
                    "m.profile_sha256, m.created_at, "
                    "row_to_json(m)::jsonb::text AS _canonical_row "
                    "FROM public.model_calls AS m ORDER BY m.id"
                ).fetchall()
                return build_snapshot(
                    rows, as_of=metadata["as_of"], source_identity=identity,
                    transaction_proof=proof,
                )
    except LedgerExportError:
        raise
    except Exception:
        raise LedgerExportError("ledger_database_read_failed") from None


def _check_unlinked(path: Path):
    for component in [*reversed(path.parents), path]:
        if component.exists() or component.is_symlink():
            info = component.lstat()
            if stat.S_ISLNK(info.st_mode) or (
                getattr(info, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
            ):
                _fail("ledger_linked_output_path")


def validate_output_path(output: Path) -> Path:
    output = Path(output)
    if (
        not output.is_absolute() or ".." in output.parts or output.suffix.lower() != ".json"
        or output.is_reserved()
        or any(":" in part or part.endswith((" ", ".")) for part in output.parts[1:])
    ):
        _fail("ledger_invalid_output_path")
    try:
        output.relative_to(OUTPUT_ROOT)
    except ValueError:
        raise LedgerExportError("ledger_output_outside_lesson29") from None
    _check_unlinked(output)
    if output.exists():
        _fail("ledger_output_exists")
    return output


def export_snapshot(
    output: Path, *, env_path: Path = ROOT / ".env", connect: Callable | None = None,
) -> dict:
    """Produce a new local JSON file; no fallback source or service lifecycle action."""
    try:
        output = validate_output_path(output)
        # Parse bindings directly: no interpolation or python-dotenv warning logs
        # (even malformed configuration must expose only our stable error code).
        dsn = None
        if env_path.is_file():
            with env_path.open(encoding="utf-8") as handle:
                for binding in parse_stream(handle):
                    if binding.error:
                        _fail("ledger_invalid_environment_file")
                    if binding.key == "DOCMIND_DATABASE_URL":
                        dsn = binding.value
        if not dsn:
            _fail("ledger_database_url_missing")
        snapshot = read_snapshot(dsn, connect=connect)
        payload = json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        _check_unlinked(output.parent)
        output.parent.mkdir(parents=True, exist_ok=True)
        validate_output_path(output)
        try:
            with output.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
        except FileExistsError:
            raise LedgerExportError("ledger_output_exists") from None
        return snapshot
    except LedgerExportError:
        raise
    except Exception:
        raise LedgerExportError("ledger_export_failed") from None


class _SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise LedgerExportError("ledger_invalid_arguments")


def main(argv=None):
    try:
        parser = _SafeParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args(argv)
        export_snapshot(args.output)
    except LedgerExportError as error:
        raise SystemExit(str(error)) from None
    except Exception:
        raise SystemExit("ledger_export_failed") from None
    print("ledger_exported")


if __name__ == "__main__":
    main()
