"""Initialize missing local broker credentials without rotating or printing secrets."""

from pathlib import Path
from secrets import token_urlsafe
from urllib.parse import quote, unquote, urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    path = ROOT / ".env"
    existing = dotenv_values(path) if path.exists() else {}
    password_key = "DOCMIND_REDIS_PASSWORD"
    url_key = "DOCMIND_REDIS_URL"
    if any(key in existing and not existing[key] for key in (password_key, url_key)):
        raise RuntimeError("Empty Redis credentials require an explicit local correction")
    password = existing.get(password_key)
    redis_url = existing.get(url_key)
    if redis_url:
        try:
            parsed = urlsplit(redis_url)
            valid = (
                parsed.scheme == "redis"
                and parsed.username == "docmind_broker"
                and parsed.hostname == "127.0.0.1"
                and parsed.port == 16379
                and parsed.path == "/0"
                and not parsed.query
                and not parsed.fragment
                and bool(parsed.password)
            )
        except ValueError:
            valid = False
        if not valid:
            raise RuntimeError("Existing Redis URL differs from this local broker deployment")
        url_password = unquote(parsed.password)
        if password and password != url_password:
            raise RuntimeError("Redis password and URL disagree; existing secrets were preserved")
        password = password or url_password
    password = password or token_urlsafe(32)
    values = {
        password_key: password,
        url_key: f"redis://docmind_broker:{quote(password, safe='')}@127.0.0.1:16379/0",
    }
    missing = {key: value for key, value in values.items() if key not in existing}
    if missing:
        with path.open("a", encoding="utf-8", newline="\n") as output:
            output.write(
                "\n# Lesson 18: dedicated local Redis broker; ingestion enabled separately.\n"
            )
            for key, value in missing.items():
                output.write(f"{key}={value}\n")
    for relative in ("redis", "worker/tmp", "worker/parse-jobs", "lesson18"):
        (ROOT / "data" / relative).mkdir(parents=True, exist_ok=True)
    print(f"Ingestion environment ready; added {len(missing)} missing keys. Secrets not displayed.")


if __name__ == "__main__":
    main()
