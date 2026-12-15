"""Protect original SQL rows and historical lessons before resource acceptance."""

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
DIRECTORY = ROOT / "data/lesson22"


def histories():
    paths = []
    for number in (12, 15, 16, 17, 18, 19, 20, 21):
        paths.extend((ROOT / f"data/lesson{number}").rglob("*"))
        paths.extend((ROOT / "data").glob(f"lesson{number}-*.json"))
        paths.extend((ROOT / "data").glob(f"lesson{number}-*.md"))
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
        raise RuntimeError("Project evidence must remain on D drive")
    database = Database(Settings().database_url.get_secret_value())
    baseline = DIRECTORY / "before-resources.json"
    try:
        if args.mode == "before":
            if baseline.exists():
                raise RuntimeError("Original baseline is immutable")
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
            (DIRECTORY / "before-resources.dump").write_bytes(completed.stdout)
            tables = snapshot(database)
            identities = {}
            with database.engine.connect() as connection:
                inspector = inspect(connection)
                for name in tables:
                    primary = inspector.get_pk_constraint(name)["constrained_columns"]
                    if not primary:
                        raise RuntimeError("Complete primary keys are required")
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
                    "Historical app-runtime logs may finish when their service stops."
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
        current_history = histories()
        changed_files = [
            name
            for name, digest in before["history"].items()
            if current_history.get(name) != digest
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
