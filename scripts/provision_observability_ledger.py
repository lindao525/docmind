"""Provision a project-local view-only observer. Never print passwords or SQL errors."""

import argparse
import os
import secrets
from pathlib import Path

import psycopg
from dotenv import dotenv_values
from psycopg import sql
from sqlalchemy.engine import URL, make_url

from app.config import Settings

ROOT = Path(__file__).resolve().parents[1]
ROLE = "docmind_observer"
OWNERSHIP_MARKER = "docmind.observability.readonly.v1"
PASSWORD_KEY = "DOCMIND_OBSERVABILITY_LEDGER_PASSWORD"
URL_KEY = "DOCMIND_OBSERVABILITY_LEDGER_DATABASE_URL"


def initialize_credentials(path: Path = ROOT / ".env") -> str:
    """Update only two ignored local settings, preserving all unrelated values."""
    values = dotenv_values(path)
    password = values.get(PASSWORD_KEY) or secrets.token_urlsafe(48)
    if len(password.encode()) < 32 or any(char.isspace() for char in password):
        raise ValueError("invalid_ledger_password")
    url = URL.create(
        "postgresql+psycopg",
        username=ROLE,
        password=password,
        host="127.0.0.1",
        port=15432,
        database="docmind",
    ).render_as_string(hide_password=False)
    changes = {PASSWORD_KEY: password, URL_KEY: url}
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    result, seen = [], set()
    for line in lines:
        key = line.split("=", 1)[0].strip()
        if key in changes:
            if key not in seen:
                result.append(f"{key}={changes[key]}")
                seen.add(key)
        else:
            result.append(line)
    result.extend(f"{key}={value}" for key, value in changes.items() if key not in seen)
    # Atomic replacement avoids partial credentials if initialization is interrupted.
    temporary = path.with_name(path.name + ".ledger.tmp")
    try:
        temporary.write_text("\n".join(result) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return password


def provision(connection, password: str, *, role: str = ROLE, schema: str = "public"):
    """Admin-only DDL; exporter never receives this connection or application role."""
    identifier = sql.Identifier(role)
    schema_id = sql.Identifier(schema)
    database = connection.execute("SELECT current_database()").fetchone()[0]
    database_id = sql.Identifier(database)
    with connection.transaction():
        existing = connection.execute(
            "SELECT shobj_description(oid, 'pg_authid') FROM pg_roles WHERE rolname = %s",
            (role,),
        ).fetchone()
        if existing is not None and existing[0] != OWNERSHIP_MARKER:
            # A global role name alone does not prove ownership. In particular,
            # never remove privileges/memberships from an unrelated existing role.
            raise ValueError("observability_ledger_role_ownership_mismatch")
        if existing is None:
            connection.execute(sql.SQL("CREATE ROLE {} LOGIN").format(identifier))
            connection.execute(
                sql.SQL("COMMENT ON ROLE {} IS {}").format(
                    identifier, sql.Literal(OWNERSHIP_MARKER)
                )
            )
        connection.execute(
            sql.SQL("""
            ALTER ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
            NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD {}
        """).format(identifier, sql.Literal(password))
        )
        memberships = connection.execute(
            """
            SELECT parent.rolname FROM pg_auth_members membership
            JOIN pg_roles parent ON parent.oid = membership.roleid
            JOIN pg_roles member ON member.oid = membership.member
            WHERE member.rolname = %s
        """,
            (role,),
        ).fetchall()
        for (membership,) in memberships:
            connection.execute(
                sql.SQL("REVOKE {} FROM {}").format(sql.Identifier(membership), identifier)
            )
        connection.execute(
            sql.SQL("REVOKE ALL ON DATABASE {} FROM {}").format(database_id, identifier)
        )
        connection.execute(
            sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(database_id, identifier)
        )
        connection.execute(sql.SQL("REVOKE ALL ON SCHEMA {} FROM {}").format(schema_id, identifier))
        connection.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(schema_id, identifier))
        connection.execute(
            sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA {} FROM {}").format(schema_id, identifier)
        )
        connection.execute(
            sql.SQL("REVOKE ALL ON ALL SEQUENCES IN SCHEMA {} FROM {}").format(
                schema_id, identifier
            )
        )
        connection.execute(
            sql.SQL("GRANT SELECT ON {}.observability_model_usage TO {}").format(
                schema_id, identifier
            )
        )
        for setting, value in (
            ("default_transaction_read_only", "on"),
            ("statement_timeout", "5s"),
            ("lock_timeout", "2s"),
        ):
            connection.execute(
                sql.SQL("ALTER ROLE {} IN DATABASE {} SET {} = {}").format(
                    identifier, database_id, sql.Identifier(setting), sql.Literal(value)
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize-env-only", action="store_true")
    args = parser.parse_args()
    try:
        password = initialize_credentials()
        if not args.initialize_env_only:
            settings = Settings()
            if settings.database_url is None or settings.postgres_admin_password is None:
                raise ValueError("local_administration_credentials_required")
            admin_url = make_url(settings.database_url.get_secret_value()).set(
                drivername="postgresql",
                username="docmind_admin",
                password=settings.postgres_admin_password.get_secret_value(),
            )
            with psycopg.connect(admin_url.render_as_string(hide_password=False)) as connection:
                provision(connection, password)
    except Exception:
        raise SystemExit("observability_ledger_provision_failed") from None
    print(
        "observability_ledger_credentials_ready"
        if args.initialize_env_only
        else "observability_ledger_role_ready"
    )


if __name__ == "__main__":
    main()
