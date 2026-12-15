"""Generate local-only credentials without printing secrets or overwriting existing values."""

from pathlib import Path
from secrets import token_urlsafe

from dotenv import dotenv_values

root = Path(__file__).resolve().parents[1]
path = root / ".env"
existing = dotenv_values(path) if path.exists() else {}
database_password = existing.get("DOCMIND_POSTGRES_PASSWORD") or token_urlsafe(24)
values = {
    "DOCMIND_STORAGE_ENABLED": "true",
    "DOCMIND_POSTGRES_ADMIN_PASSWORD": token_urlsafe(32),
    "DOCMIND_POSTGRES_PASSWORD": database_password,
    "DOCMIND_DATABASE_URL": f"postgresql+psycopg://docmind:{database_password}@127.0.0.1:15432/docmind",
    "DOCMIND_S3_ENDPOINT_URL": "http://127.0.0.1:19000",
    "DOCMIND_S3_ACCESS_KEY": f"docmind{token_urlsafe(12)}",
    "DOCMIND_S3_SECRET_KEY": token_urlsafe(32),
    "DOCMIND_S3_BUCKET": "docmind-originals",
    "DOCMIND_S3_REGION": "us-east-1",
    "DOCMIND_QDRANT_URL": "http://127.0.0.1:16333",
    "DOCMIND_QDRANT_API_KEY": token_urlsafe(32),
}
missing = {key: value for key, value in values.items() if key not in existing}
if missing:
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(
            "\n# Local development storage; generated credentials must not be committed.\n"
        )
        for key, value in missing.items():
            output.write(f"{key}={value}\n")
print(f"Local environment ready; added {len(missing)} missing keys. Secret values not displayed.")

if __name__ == "__main__":
    # Compose validates all interpolated fields, including the identity services.
    from scripts.init_ingestion_env import main as initialize_ingestion_environment
    from scripts.init_keycloak_env import main as initialize_identity_environment

    initialize_identity_environment()
    initialize_ingestion_environment()
