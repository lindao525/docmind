"""Initialize local telemetry credentials without displaying or rotating secrets."""

import os
import re
from pathlib import Path
from secrets import token_urlsafe

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
SECRET_FILES = {
    "DOCMIND_OBSERVABILITY_INGEST_TOKEN": "otel-ingest-token",
    "DOCMIND_OBSERVABILITY_SCRAPE_TOKEN": "otel-scrape-token",
    "DOCMIND_GRAFANA_ADMIN_PASSWORD": "grafana-admin-password",
}
COLLECTOR_TOKEN_KEY = "DOCMIND_OBSERVABILITY_COLLECTOR_TOKEN"
COLLECTOR_TOKEN_FILENAME = "otel-collector-token"


def collector_token(existing: dict, path: Path, other_secrets: set[str]) -> str:
    """Migrate the private credential out of .env without rotating an existing file."""
    file_value = None
    if path.exists():
        try:
            file_value = path.read_bytes().decode("ascii")
        except UnicodeDecodeError:
            raise RuntimeError("Invalid private Collector credential file") from None
    legacy = existing.get(COLLECTOR_TOKEN_KEY)
    if COLLECTOR_TOKEN_KEY in existing and not legacy:
        raise RuntimeError("Invalid legacy Collector credential")
    if file_value is not None and legacy is not None and file_value != legacy:
        raise RuntimeError("Private Collector credential file and legacy environment disagree")
    value = file_value or legacy or token_urlsafe(48)
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", value) or value in other_secrets:
        raise RuntimeError("Invalid or reused private Collector credential")
    return value


def prepare_values(existing: dict) -> dict[str, str]:
    values = {}
    keys = (*SECRET_FILES, "DOCMIND_OBSERVABILITY_PSEUDONYM_KEY")
    for key in keys:
        value = existing.get(key)
        if key in existing and (
            not value or len(value.encode()) < 32 or any(c.isspace() for c in value)
        ):
            raise RuntimeError("Existing observability secret needs explicit local correction")
        values[key] = value or token_urlsafe(48)
    if len(set(values.values())) != len(values):
        raise RuntimeError("Observability credentials must be independent")
    username = existing.get("DOCMIND_GRAFANA_ADMIN_USERNAME", "docmind_admin")
    if username != "docmind_admin":
        raise RuntimeError("Existing Grafana admin username differs from local provisioning")
    values["DOCMIND_GRAFANA_ADMIN_USERNAME"] = username
    values["DOCMIND_OBSERVABILITY_ENABLED"] = existing.get("DOCMIND_OBSERVABILITY_ENABLED", "true")
    return {key: value for key, value in values.items() if key not in existing}


def main() -> None:
    path = ROOT / ".env"
    existing = dotenv_values(path) if path.exists() else {}
    missing = prepare_values(existing)
    combined = {**existing, **missing}
    secrets_dir = ROOT / "data" / "observability" / "secrets"
    secrets_dir.mkdir(parents=True, exist_ok=True)
    private_path = secrets_dir / COLLECTOR_TOKEN_FILENAME
    private_value = collector_token(
        existing,
        private_path,
        {combined[key] for key in (*SECRET_FILES, "DOCMIND_OBSERVABILITY_PSEUDONYM_KEY")},
    )
    for key, filename in SECRET_FILES.items():
        destination = secrets_dir / filename
        value = combined[key]
        if destination.exists() and destination.read_text(encoding="utf-8").strip() != value:
            raise RuntimeError("Secret file and environment disagree; refusing silent rotation")
    original = path.read_bytes().decode("utf-8") if path.exists() else ""
    content = "".join(
        line
        for line in original.splitlines(keepends=True)
        if line.split("=", 1)[0].strip() != COLLECTOR_TOKEN_KEY
    )
    if missing:
        content += "\n# Lesson 23: authenticated local observability.\n"
        content += "".join(f"{key}={value}\n" for key, value in missing.items())
    if content != original:
        temporary = path.with_name(path.name + ".observability.tmp")
        temporary.write_bytes(content.encode("utf-8"))
        os.replace(temporary, path)
    if not private_path.exists():
        private_path.write_bytes(private_value.encode("ascii"))
    for key, filename in SECRET_FILES.items():
        destination = secrets_dir / filename
        # Write exact bytes: Windows CRLF would become part of Grafana's password.
        if not destination.exists() or destination.read_bytes() != combined[key].encode("utf-8"):
            destination.write_bytes(combined[key].encode("utf-8"))
    for directory in ("data/observability/logs", "data/worker/observability/logs", "data/lesson23"):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    print(f"Observability environment ready; added {len(missing)} keys. Secrets not displayed.")


if __name__ == "__main__":
    main()
