"""Initialize Lesson 22 local secrets; preserve existing credentials and draft policy."""

from pathlib import Path
from secrets import token_urlsafe
from urllib.parse import quote, unquote, urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def prepare_values(existing: dict) -> dict[str, str]:
    values = {}
    for label, user, port, url_key in (
        ("CONTROL", "docmind_control", 16380, "DOCMIND_CONTROL_REDIS_URL"),
        ("ANSWER_CACHE", "docmind_cache", 16381, "DOCMIND_ANSWER_CACHE_REDIS_URL"),
    ):
        password_key = f"DOCMIND_{label}_REDIS_PASSWORD"
        if any(key in existing and not existing[key] for key in (password_key, url_key)):
            raise RuntimeError("Empty resource Redis credentials require explicit local correction")
        password, url = existing.get(password_key), existing.get(url_key)
        if url:
            try:
                parsed = urlsplit(url)
                valid = (
                    parsed.scheme == "redis"
                    and parsed.username == user
                    and parsed.hostname == "127.0.0.1"
                    and parsed.port == port
                    and parsed.path == "/0"
                    and not parsed.query
                    and not parsed.fragment
                    and bool(parsed.password)
                )
            except ValueError:
                valid = False
            if not valid:
                raise RuntimeError("Existing resource Redis URL differs from the local deployment")
            if password and password != unquote(parsed.password):
                raise RuntimeError("Existing resource Redis password and URL disagree")
            password = password or unquote(parsed.password)
        password = password or token_urlsafe(32)
        values[password_key] = password
        values[url_key] = f"redis://{user}:{quote(password, safe='')}@127.0.0.1:{port}/0"
    for key in ("DOCMIND_RESOURCE_KEY_SECRET", "DOCMIND_ANSWER_CACHE_SECRET"):
        if key in existing and (not existing[key] or len(existing[key].encode()) < 32):
            raise RuntimeError(
                "Existing resource/cache signing secret must contain at least 32 bytes"
            )
        values[key] = existing.get(key) or token_urlsafe(48)
    return {key: value for key, value in values.items() if key not in existing}


def main() -> None:
    path = ROOT / ".env"
    existing = dotenv_values(path) if path.exists() else {}
    missing = prepare_values(existing)
    if missing:
        with path.open("a", encoding="utf-8", newline="\n") as output:
            output.write(
                "\n# Lesson 22: isolated local resource control and transient answer cache.\n"
            )
            for key, value in missing.items():
                output.write(f"{key}={value}\n")
    for directory in ("resource-control", "answer-cache", "lesson22"):
        (ROOT / "data" / directory).mkdir(parents=True, exist_ok=True)
    print(f"Resource environment ready; added {len(missing)} keys. Secrets not displayed.")


if __name__ == "__main__":
    main()
