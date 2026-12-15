"""Create missing loopback Keycloak secrets without displaying or overwriting them."""

from pathlib import Path
from secrets import token_urlsafe

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    path = ROOT / ".env"
    existing = dotenv_values(path) if path.exists() else {}
    values = {
        "DOCMIND_KEYCLOAK_DB_ADMIN_PASSWORD": token_urlsafe(32),
        "DOCMIND_KEYCLOAK_DB_PASSWORD": token_urlsafe(32),
        "DOCMIND_KEYCLOAK_ADMIN_USERNAME": "docmind-bootstrap",
        "DOCMIND_KEYCLOAK_ADMIN_PASSWORD": token_urlsafe(32),
        "DOCMIND_DEMO_ADMIN_PASSWORD": token_urlsafe(24),
        "DOCMIND_DEMO_EDITOR_PASSWORD": token_urlsafe(24),
        "DOCMIND_DEMO_READER_PASSWORD": token_urlsafe(24),
        "DOCMIND_DEMO_OUTSIDER_PASSWORD": token_urlsafe(24),
    }
    # Empty existing entries require an explicit local correction, never a surprise reset.
    missing = {key: value for key, value in values.items() if key not in existing}
    if missing:
        with path.open("a", encoding="utf-8", newline="\n") as output:
            output.write("\n# Lesson 17: local Keycloak and fictional demonstration accounts.\n")
            for key, value in missing.items():
                output.write(f"{key}={value}\n")
    print(f"Keycloak environment ready; added {len(missing)} missing keys. Secrets not displayed.")


if __name__ == "__main__":
    main()
