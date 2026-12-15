"""Preserve complete pre-migration rows and historical evidence without secrets."""

import argparse
import json
import subprocess
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from sqlalchemy import inspect, text

from app.config import Settings
from app.database import Database

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson20"


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))


def snapshot(database, previous=None, identities=None):
    result = {}
    with database.engine.connect() as connection:
        inspector = inspect(connection)
        names = previous or {
            name: {"columns": [c["name"] for c in inspector.get_columns(name)]}
            for name in inspector.get_table_names()
            if name != "alembic_version"
        }
        for name, original in names.items():
            columns = original["columns"]
            quoted = ", ".join('"' + c.replace('"', '""') + '"' for c in columns)
            rows = connection.execute(text(f'SELECT {quoted} FROM "{name}"')).mappings()
            if identities is not None:
                original = identities[name]
                wanted = set(original["keys"])
                rows = (
                    row
                    for row in rows
                    if encode([row[column] for column in original["primary_key"]]) in wanted
                )
            canonical = sorted(encode(dict(row)) for row in rows)
            result[name] = {
                "columns": columns,
                "count": len(canonical),
                "sha256": sha256("\n".join(canonical).encode()).hexdigest(),
            }
    return result


def histories():
    paths = [ROOT / "data/lesson12-latest-run.json"]
    for number in (12, 15, 16, 17, 18, 19):
        paths.extend((ROOT / f"data/lesson{number}").rglob("*.json"))
    return {
        p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(paths))
        if p.is_file()
    }


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", "utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("before", "after-migration", "seal-original-keys", "after-native")
    )
    args = parser.parse_args()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    if DIRECTORY.resolve().drive.lower() != "d:":
        raise RuntimeError("Evidence must remain on D drive")
    database = Database(Settings().database_url.get_secret_value())
    before_path = DIRECTORY / "before-migration.json"
    try:
        if args.mode == "before":
            if before_path.exists():
                raise RuntimeError("Existing baseline is immutable")
            completed = subprocess.run(
                [
                    "docker",
                    "compose",
                    "--project-name",
                    "docmind",
                    "exec",
                    "-T",
                    "postgres",
                    "pg_dump",
                    "-U",
                    "docmind_admin",
                    "-d",
                    "docmind",
                    "-Fc",
                ],
                cwd=ROOT,
                capture_output=True,
                check=True,
                timeout=120,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            dump = DIRECTORY / "before-migration.dump"
            dump.write_bytes(completed.stdout)
            value = {
                "at": datetime.now(UTC).isoformat(),
                "tables": snapshot(database),
                "history": histories(),
                "dump_bytes": dump.stat().st_size,
                "dump_sha256": sha256(completed.stdout).hexdigest(),
            }
            write(before_path, value)
            print(
                encode(
                    {
                        "status": "saved",
                        "tables": len(value["tables"]),
                        "dump_bytes": value["dump_bytes"],
                    }
                )
            )
            return
        before = json.loads(before_path.read_text("utf-8"))
        keys_path = DIRECTORY / "before-native-original-keys.json"
        if args.mode == "seal-original-keys":
            if keys_path.exists() or snapshot(database, before["tables"]) != before["tables"]:
                raise RuntimeError("Original rows changed or original keys already sealed")
            identities = {}
            with database.engine.connect() as connection:
                inspector = inspect(connection)
                for name in before["tables"]:
                    primary = inspector.get_pk_constraint(name)["constrained_columns"]
                    if not primary:
                        raise RuntimeError("Full primary key required for preservation proof")
                    quoted = ",".join('"' + column + '"' for column in primary)
                    keys = sorted(
                        encode(list(row))
                        for row in connection.execute(text(f'SELECT {quoted} FROM "{name}"'))
                    )
                    identities[name] = {"primary_key": primary, "keys": keys}
            write(keys_path, identities)
            print(encode({"status": "original_primary_keys_sealed", "tables": len(identities)}))
            return
        identities = (
            json.loads(keys_path.read_text("utf-8")) if args.mode == "after-native" else None
        )
        current = snapshot(database, before["tables"], identities)
        comparisons = {
            name: {
                "unchanged": original == current[name],
                "before": original,
                "after": current[name],
            }
            for name, original in before["tables"].items()
        }
        history = histories()
        changed_history = [
            name for name, digest in before["history"].items() if history.get(name) != digest
        ]
        changed_tables = [name for name, check in comparisons.items() if not check["unchanged"]]
        value = {
            "at": datetime.now(UTC).isoformat(),
            "mode": args.mode,
            "tables": comparisons,
            "changed_tables": changed_tables,
            "changed_historical_files": changed_history,
        }
        write(DIRECTORY / (args.mode + "-preservation.json"), value)
        print(
            encode(
                {
                    "mode": args.mode,
                    "changed_tables": changed_tables,
                    "changed_historical_files": changed_history,
                }
            )
        )
        if changed_history or (args.mode == "after-migration" and changed_tables):
            raise RuntimeError("Historical preservation check failed")
    finally:
        database.close()


if __name__ == "__main__":
    main()
