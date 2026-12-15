"""Freeze original rows and lesson evidence before streaming acceptance.

Only PostgreSQL metadata/keys and digests are printed. The pg_dump, original keys,
logs and verification records remain in the ignored D-drive project data folder.
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from sqlalchemy import inspect, text

from app.config import Settings
from app.database import Database
from scripts.lesson20_evidence import encode, snapshot

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/lesson21"


def histories():
    paths = [ROOT / "data/lesson12-latest-run.json"]
    for number in (12, 15, 16, 17, 18, 19, 20):
        paths.extend((ROOT / f"data/lesson{number}").rglob("*"))
    return {
        p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(paths))
        if p.is_file() and not p.name.startswith("app-runtime")
    }


def write(name, value):
    (DIRECTORY / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", "utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("before", "after"))
    args = parser.parse_args()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    if DIRECTORY.resolve().drive.lower() != "d:":
        raise RuntimeError("Evidence must remain on D drive")
    database = Database(Settings().database_url.get_secret_value())
    baseline = DIRECTORY / "before-streaming.json"
    try:
        if args.mode == "before":
            if baseline.exists():
                raise RuntimeError("Original snapshot already exists")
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
            (DIRECTORY / "before-streaming.dump").write_bytes(completed.stdout)
            tables = snapshot(database)
            identities = {}
            with database.engine.connect() as connection:
                inspector = inspect(connection)
                for name in tables:
                    primary = inspector.get_pk_constraint(name)["constrained_columns"]
                    if not primary:
                        raise RuntimeError("Complete primary keys required")
                    quoted = ",".join('"' + column + '"' for column in primary)
                    keys = sorted(
                        encode(list(row))
                        for row in connection.execute(text(f'SELECT {quoted} FROM "{name}"'))
                    )
                    identities[name] = {"primary_key": primary, "keys": keys}
                head = connection.scalar(text("SELECT version_num FROM alembic_version"))
            value = {
                "at_utc": datetime.now(UTC).isoformat(),
                "database_head": head,
                "tables": tables,
                "identities": identities,
                "history": histories(),
                "excluded_mutable_files": (
                    "Historical app-runtime*.log may finish on process shutdown; "
                    "all other lesson artifacts are frozen."
                ),
                "dump_bytes": len(completed.stdout),
                "dump_sha256": sha256(completed.stdout).hexdigest(),
            }
            write(baseline.name, value)
            print(
                encode(
                    {
                        "status": "saved",
                        "tables": len(tables),
                        "historical_files": len(value["history"]),
                        "dump_bytes": value["dump_bytes"],
                        "database_head": head,
                    }
                )
            )
            return
        before = json.loads(baseline.read_text("utf-8"))
        current = snapshot(database, before["tables"], before["identities"])
        changed = [name for name, value in before["tables"].items() if current[name] != value]
        history = histories()
        changed_files = [
            name for name, digest in before["history"].items() if history.get(name) != digest
        ]
        value = {
            "at_utc": datetime.now(UTC).isoformat(),
            "original_tables": len(current),
            "changed_tables": changed,
            "historical_files": len(before["history"]),
            "changed_historical_files": changed_files,
            "before": before["tables"],
            "after_original_rows": current,
        }
        write("history-preservation.json", value)
        print(
            encode(
                {
                    k: value[k]
                    for k in (
                        "original_tables",
                        "changed_tables",
                        "historical_files",
                        "changed_historical_files",
                    )
                }
            )
        )
        if changed or changed_files:
            raise RuntimeError("Original history changed")
    finally:
        database.close()


if __name__ == "__main__":
    main()
